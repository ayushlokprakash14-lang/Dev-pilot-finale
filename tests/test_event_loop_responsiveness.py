"""Regression tests proving synchronous agent execution does not block the FastAPI event loop."""

import asyncio
import threading
import time

import httpx

from app.agent import (
    AgentPlanner,
    AgentState,
    ConversationMessage,
    ExecutionPlan,
    PlannedToolCall,
    PlannerTurn,
)
from app.agent.llm import PlannerError
from app.config import Settings
from app.main import create_app
from app.tools import ToolMetadata


class _BlockingSyncPlanner(AgentPlanner):
    """Planner that blocks on a threading.Event to simulate a slow synchronous run."""

    def __init__(
        self,
        started_event: threading.Event,
        release_event: threading.Event,
        *,
        fail_planner: bool = False,
        raise_unhandled: bool = False,
    ) -> None:
        self._started = started_event
        self._release = release_event
        self._fail_planner = fail_planner
        self._raise_unhandled = raise_unhandled

    def create_plan(
        self,
        *,
        objective: str,
        tools: list[ToolMetadata],
        workspace_context: str | None = None,
    ) -> ExecutionPlan:
        self._started.set()
        released = self._release.wait(timeout=5.0)
        assert released, "Blocking planner timed out waiting for release_event."
        if self._fail_planner:
            raise PlannerError("Simulated planner failure.", retryable=False)
        if self._raise_unhandled:
            raise RuntimeError("Simulated unhandled sync failure.")
        return ExecutionPlan(summary="Complete sync task", steps=["Finish cleanly"])

    def next_turn(
        self,
        *,
        objective: str,
        plan: ExecutionPlan,
        history: list[ConversationMessage],
        tools: list[ToolMetadata],
    ) -> PlannerTurn:
        return PlannerTurn(is_complete=True, final_answer="Blocked sync run finished.")


class _AsyncDeleteApprovalPlanner(AgentPlanner):
    """Planner issuing one high-risk delete_file call to test async approval flow."""

    def create_plan(
        self,
        *,
        objective: str,
        tools: list[ToolMetadata],
        workspace_context: str | None = None,
    ) -> ExecutionPlan:
        return ExecutionPlan(summary="Delete target", steps=["Delete obsolete.txt"])

    def next_turn(
        self,
        *,
        objective: str,
        plan: ExecutionPlan,
        history: list[ConversationMessage],
        tools: list[ToolMetadata],
    ) -> PlannerTurn:
        if len(history) == 1:
            return PlannerTurn(
                tool_calls=[
                    PlannedToolCall(name="delete_file", arguments={"path": "obsolete.txt"})
                ]
            )
        return PlannerTurn(is_complete=True, final_answer="Deleted obsolete.txt.")


def _isolated_settings(tmp_path, ws_root) -> Settings:
    return Settings(
        _env_file=None,
        environment="test",
        workspace_root=ws_root,
        run_db_path=tmp_path / "runs.db",
        workspace_config_path=tmp_path / "workspace.json",
        require_approval_for_risky_ops=True,
    )


async def _wait_for_thread_event(event: threading.Event, timeout_s: float = 3.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not event.is_set():
        assert time.monotonic() < deadline, "Timed out waiting for blocking planner to start."
        await asyncio.sleep(0.01)


def test_sync_agent_run_does_not_block_event_loop_endpoints(tmp_path) -> None:
    """Health, system info, workspace files, run listing, and switch guard stay responsive."""
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()
    (ws_a / "sample.txt").write_text("hello responsiveness\n", encoding="utf-8", newline="\n")

    started_event = threading.Event()
    release_event = threading.Event()
    app = create_app(_isolated_settings(tmp_path, ws_a))
    app.state.planner_factory = lambda _s: _BlockingSyncPlanner(started_event, release_event)

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            sync_task = asyncio.create_task(
                client.post("/api/v1/agent/run", json={"objective": "Inspect workspace"})
            )
            try:
                await _wait_for_thread_event(started_event)
                assert not sync_task.done()

                health_res = await asyncio.wait_for(client.get("/health"), timeout=2.0)
                assert health_res.status_code == 200
                assert health_res.json()["status"] == "ok"

                info_res = await asyncio.wait_for(client.get("/api/v1/system/info"), timeout=2.0)
                assert info_res.status_code == 200
                assert info_res.json()["workspace_root"] == str(ws_a.resolve())

                files_res = await asyncio.wait_for(client.get("/api/v1/workspace/files"), timeout=2.0)
                assert files_res.status_code == 200
                assert any(e["path"] == "sample.txt" for e in files_res.json()["entries"])

                file_res = await asyncio.wait_for(
                    client.get("/api/v1/workspace/file", params={"path": "sample.txt"}),
                    timeout=2.0,
                )
                assert file_res.status_code == 200
                assert file_res.json()["content"] == "hello responsiveness"

                runs_res = await asyncio.wait_for(client.get("/api/v1/agent/runs"), timeout=2.0)
                assert runs_res.status_code == 200
                assert isinstance(runs_res.json(), list)

                ws_status_res = await asyncio.wait_for(client.get("/api/v1/workspace"), timeout=2.0)
                assert ws_status_res.status_code == 200
                assert ws_status_res.json()["can_switch"] is False
                assert ws_status_res.json()["active_runs_count"] >= 1

                switch_blocked = await asyncio.wait_for(
                    client.put("/api/v1/workspace", json={"workspace_root": str(ws_b)}),
                    timeout=2.0,
                )
                assert switch_blocked.status_code == 409
                assert switch_blocked.json()["error"]["code"] == "WORKSPACE_SWITCH_BLOCKED"

                assert not sync_task.done()
            finally:
                release_event.set()
                sync_response = await asyncio.wait_for(sync_task, timeout=5.0)

            assert sync_response.status_code == 200
            assert sync_response.json()["status"] == AgentState.COMPLETED

            switch_ok = await asyncio.wait_for(
                client.put("/api/v1/workspace", json={"workspace_root": str(ws_b)}),
                timeout=2.0,
            )
            assert switch_ok.status_code == 200
            assert switch_ok.json()["workspace_root"] == str(ws_b.resolve())

    asyncio.run(_scenario())


def test_async_run_polling_and_approval_resume_work_during_blocked_sync_run(tmp_path) -> None:
    """Async run start, polling, and high-risk approval/resume complete while a sync run blocks."""
    ws_a = tmp_path / "ws_a"
    ws_a.mkdir()
    target = ws_a / "obsolete.txt"
    target.write_text("to delete\n", encoding="utf-8", newline="\n")

    started_event = threading.Event()
    release_event = threading.Event()

    def _planner_for_run(settings: Settings) -> AgentPlanner:
        # Distinguish sync blocking run vs async approval run cleanly without shared turn state.
        # Both instances inspect objective inside create_plan via an inline router wrapper.
        class _RouterPlanner(AgentPlanner):
            def __init__(self) -> None:
                self._delegate: AgentPlanner | None = None

            def create_plan(
                self,
                *,
                objective: str,
                tools: list[ToolMetadata],
                workspace_context: str | None = None,
            ) -> ExecutionPlan:
                if "block" in objective.lower():
                    self._delegate = _BlockingSyncPlanner(started_event, release_event)
                else:
                    self._delegate = _AsyncDeleteApprovalPlanner()
                return self._delegate.create_plan(
                    objective=objective, tools=tools, workspace_context=workspace_context
                )

            def next_turn(
                self,
                *,
                objective: str,
                plan: ExecutionPlan,
                history: list[ConversationMessage],
                tools: list[ToolMetadata],
            ) -> PlannerTurn:
                assert self._delegate is not None
                return self._delegate.next_turn(
                    objective=objective, plan=plan, history=history, tools=tools
                )

        return _RouterPlanner()

    app = create_app(_isolated_settings(tmp_path, ws_a))
    app.state.planner_factory = _planner_for_run

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            sync_task = asyncio.create_task(
                client.post("/api/v1/agent/run", json={"objective": "Block sync run"})
            )
            try:
                await _wait_for_thread_event(started_event)
                assert not sync_task.done()

                start_res = await asyncio.wait_for(
                    client.post("/api/v1/agent/runs", json={"objective": "Delete obsolete.txt"}),
                    timeout=2.0,
                )
                assert start_res.status_code == 202
                run_id = start_res.json()["run_id"]

                # Poll until async run reaches AWAITING_APPROVAL
                paused = None
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    poll_res = await asyncio.wait_for(
                        client.get(f"/api/v1/agent/runs/{run_id}"), timeout=2.0
                    )
                    assert poll_res.status_code == 200
                    data = poll_res.json()
                    if data["status"] == AgentState.AWAITING_APPROVAL:
                        paused = data
                        break
                    await asyncio.sleep(0.02)
                assert paused is not None
                approval_id = paused["pending_approval"]["approval_id"]
                assert target.exists()
                assert not sync_task.done()

                # Approve and resume while the sync run is still blocked
                approve_res = await asyncio.wait_for(
                    client.post(
                        f"/api/v1/agent/runs/{run_id}/approval",
                        json={"approval_id": approval_id, "decision": "approve"},
                    ),
                    timeout=2.0,
                )
                assert approve_res.status_code == 200

                completed = None
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    poll_res = await asyncio.wait_for(
                        client.get(f"/api/v1/agent/runs/{run_id}"), timeout=2.0
                    )
                    assert poll_res.status_code == 200
                    data = poll_res.json()
                    if data["status"] in {AgentState.COMPLETED, AgentState.FAILED}:
                        completed = data
                        break
                    await asyncio.sleep(0.02)

                assert completed is not None
                assert completed["status"] == AgentState.COMPLETED
                assert completed["verified"] is True
                assert not target.exists()
                assert not sync_task.done()
            finally:
                release_event.set()
                sync_response = await asyncio.wait_for(sync_task, timeout=5.0)

            assert sync_response.status_code == 200
            assert sync_response.json()["status"] == AgentState.COMPLETED

    asyncio.run(_scenario())


def test_failed_sync_run_releases_workspace_switch_guard(tmp_path) -> None:
    """Failed synchronous runs decrement active_sync_runs so workspace switching works again."""
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()

    # Case 1: PlannerError marks run FAILED (HTTP 200) and releases guard
    started_1 = threading.Event()
    release_1 = threading.Event()
    app = create_app(_isolated_settings(tmp_path, ws_a))
    app.state.planner_factory = lambda _s: _BlockingSyncPlanner(
        started_1, release_1, fail_planner=True
    )

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            sync_task = asyncio.create_task(
                client.post("/api/v1/agent/run", json={"objective": "Fail predictably"})
            )
            try:
                await _wait_for_thread_event(started_1)
                blocked_res = await asyncio.wait_for(
                    client.put("/api/v1/workspace", json={"workspace_root": str(ws_b)}),
                    timeout=2.0,
                )
                assert blocked_res.status_code == 409
                assert blocked_res.json()["error"]["code"] == "WORKSPACE_SWITCH_BLOCKED"
            finally:
                release_1.set()
                failed_res = await asyncio.wait_for(sync_task, timeout=5.0)

            assert failed_res.status_code == 200
            assert failed_res.json()["status"] == AgentState.FAILED

            ws_after_fail = await asyncio.wait_for(client.get("/api/v1/workspace"), timeout=2.0)
            assert ws_after_fail.status_code == 200
            assert ws_after_fail.json()["can_switch"] is True
            assert ws_after_fail.json()["active_runs_count"] == 0

            # Case 2: Unhandled exception (HTTP 500) also releases guard via finally block
            started_2 = threading.Event()
            release_2 = threading.Event()
            app.state.planner_factory = lambda _s: _BlockingSyncPlanner(
                started_2, release_2, raise_unhandled=True
            )
            no_raise_transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(
                transport=no_raise_transport, base_url="http://testserver"
            ) as no_raise_client:
                crash_task = asyncio.create_task(
                    no_raise_client.post("/api/v1/agent/run", json={"objective": "Crash mid-plan"})
                )
                try:
                    await _wait_for_thread_event(started_2)
                    blocked_2 = await asyncio.wait_for(
                        client.put("/api/v1/workspace", json={"workspace_root": str(ws_b)}),
                        timeout=2.0,
                    )
                    assert blocked_2.status_code == 409
                finally:
                    release_2.set()
                    crash_res = await asyncio.wait_for(crash_task, timeout=5.0)

            assert crash_res.status_code == 500
            assert crash_res.json()["error"]["code"] == "INTERNAL_SERVER_ERROR"

            switch_ok = await asyncio.wait_for(
                client.put("/api/v1/workspace", json={"workspace_root": str(ws_b)}),
                timeout=2.0,
            )
            assert switch_ok.status_code == 200
            assert switch_ok.json()["workspace_root"] == str(ws_b.resolve())

    asyncio.run(_scenario())
