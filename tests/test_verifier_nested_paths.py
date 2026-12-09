"""Regression tests for ObjectiveVerifier nested directory resolution and deduplication."""

import hashlib

from app.agent import (
    AgentOrchestrator,
    AgentPlanner,
    AgentState,
    ConversationMessage,
    ExecutionPlan,
    PlannedToolCall,
    PlannerTurn,
)
from app.config import Settings
from app.security import SecurityPolicy, WorkspaceGuard
from app.tools import ToolMetadata, create_default_tool_registry
from app.verification import FileExpectation, ObjectiveVerifier, VerificationStatus


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_nested_directory_three_files_pass_verification(tmp_path) -> None:
    """Three files created inside a nested directory pass ObjectiveVerifier cleanly."""
    demo_dir = tmp_path / "phase6_demo"
    demo_dir.mkdir()
    (demo_dir / "README.md").write_text("# Demo\n", encoding="utf-8", newline="\n")
    (demo_dir / "config.json").write_text('{"ok": true}\n', encoding="utf-8", newline="\n")
    (demo_dir / "tasks.txt").write_text("1. Verify\n", encoding="utf-8", newline="\n")

    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    result = ObjectiveVerifier(
        objective="Create phase6_demo/README.md, phase6_demo/config.json, and phase6_demo/tasks.txt",
        security_policy=policy,
        expectations=[
            FileExpectation(path="phase6_demo/README.md", action="create_file", expected_sha256=_sha("# Demo\n")),
            FileExpectation(path="phase6_demo/config.json", action="create_file", expected_sha256=_sha('{"ok": true}\n')),
            FileExpectation(path="phase6_demo/tasks.txt", action="create_file", expected_sha256=_sha("1. Verify\n")),
        ],
        modified_files=["phase6_demo/README.md", "phase6_demo/config.json", "phase6_demo/tasks.txt"],
    ).verify()

    assert result.status == VerificationStatus.PASSED
    assert len(result.evidence) == 3


def test_nested_files_whose_basenames_appear_in_objective_do_not_false_fail(tmp_path) -> None:
    """Basenames in objective/outcomes do not trigger false root-level missing-file errors."""
    # Root README.md also exists (like in the real DevPilot repo)
    (tmp_path / "README.md").write_text("# Root Repo\n", encoding="utf-8")

    settings = Settings(workspace_root=tmp_path, max_agent_steps=10)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    class _Phase6DemoPlanner(AgentPlanner):
        def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
            return ExecutionPlan(
                summary="Create three files inside phase6_demo",
                steps=[
                    "Create phase6_demo/README.md",
                    "Create phase6_demo/config.json",
                    "Create phase6_demo/tasks.txt",
                ],
                expected_outcomes=[
                    "Created phase6_demo/README.md",
                    "Created phase6_demo/config.json",
                    "Created phase6_demo/tasks.txt",
                ],
            )

        def next_turn(
            self,
            *,
            objective: str,
            plan: ExecutionPlan,
            history: list[ConversationMessage],
            tools: list[ToolMetadata],
        ) -> PlannerTurn:
            step_idx = len(history)
            if step_idx == 1:
                return PlannerTurn(
                    tool_calls=[
                        PlannedToolCall(
                            name="create_file",
                            arguments={"path": "phase6_demo/README.md", "content": "# Phase 6 Demo\n"},
                        )
                    ]
                )
            if step_idx == 3:
                return PlannerTurn(
                    tool_calls=[
                        PlannedToolCall(
                            name="create_file",
                            arguments={"path": "phase6_demo/config.json", "content": '{"demo": 6}\n'},
                        )
                    ]
                )
            if step_idx == 5:
                return PlannerTurn(
                    tool_calls=[
                        PlannedToolCall(
                            name="create_file",
                            arguments={"path": "phase6_demo/tasks.txt", "content": "verify\n"},
                        )
                    ]
                )
            if step_idx == 7:
                return PlannerTurn(
                    tool_calls=[PlannedToolCall(name="list_files", arguments={"directory": "phase6_demo"})]
                )
            return PlannerTurn(is_complete=True, final_answer="Created and verified all 3 files.")

    # Objective mentions basenames README.md, config.json, tasks.txt inside phase6_demo
    result = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=_Phase6DemoPlanner(),
    ).run("Inside phase6_demo, create README.md, config.json, and tasks.txt")

    assert result.status == AgentState.COMPLETED
    assert result.verified is True
    assert result.verification_results[0].status == VerificationStatus.PASSED
    assert not (tmp_path / "config.json").exists()
    assert not (tmp_path / "tasks.txt").exists()


def test_genuinely_missing_nested_file_is_detected(tmp_path) -> None:
    """Missing nested deliverable phase6_demo/tasks.txt causes PARTIAL verification failure."""
    demo_dir = tmp_path / "phase6_demo"
    demo_dir.mkdir()
    (demo_dir / "README.md").write_text("# Demo\n", encoding="utf-8", newline="\n")
    (demo_dir / "config.json").write_text("{}\n", encoding="utf-8", newline="\n")
    # phase6_demo/tasks.txt intentionally NOT created!

    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    result = ObjectiveVerifier(
        objective="Create phase6_demo/README.md, config.json, and tasks.txt",
        security_policy=policy,
        expectations=[
            FileExpectation(path="phase6_demo/README.md", action="create_file", expected_sha256=_sha("# Demo\n")),
            FileExpectation(path="phase6_demo/config.json", action="create_file", expected_sha256=_sha("{}\n")),
        ],
        modified_files=["phase6_demo/README.md", "phase6_demo/config.json"],
    ).verify()

    assert result.status == VerificationStatus.PARTIAL
    assert any("phase6_demo/tasks.txt" in item and "does not exist" in item for item in result.evidence)


def test_root_file_does_not_satisfy_missing_nested_deliverable(tmp_path) -> None:
    """A file existing at workspace root does not satisfy a deliverable requested inside a subdir."""
    # README.md exists at root, NOT inside phase6_demo/
    (tmp_path / "README.md").write_text("# Root README\n", encoding="utf-8", newline="\n")
    demo_dir = tmp_path / "phase6_demo"
    demo_dir.mkdir()
    (demo_dir / "config.json").write_text("{}\n", encoding="utf-8", newline="\n")

    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))

    # Partial case: config.json created in phase6_demo, README.md missing from phase6_demo
    partial = ObjectiveVerifier(
        objective="Inside phase6_demo, create README.md and config.json",
        security_policy=policy,
        expectations=[
            FileExpectation(path="phase6_demo/config.json", action="create_file", expected_sha256=_sha("{}\n")),
        ],
        modified_files=["phase6_demo/config.json"],
    ).verify()

    assert partial.status == VerificationStatus.PARTIAL
    assert any("phase6_demo/README.md" in item and "does not exist" in item for item in partial.evidence)

    # Total failure case: nothing created in phase6_demo even though root README.md exists
    failed = ObjectiveVerifier(
        objective="Create README.md inside phase6_demo",
        security_policy=policy,
        expectations=[],
        modified_files=[],
    ).verify()

    assert failed.status == VerificationStatus.FAILED
    assert any("phase6_demo/README.md" in item for item in failed.evidence)


def test_duplicate_deliverable_references_are_deduplicated(tmp_path) -> None:
    """Repeated references with './', '\\', or bare basenames resolve to one canonical check."""
    demo_dir = tmp_path / "phase6_demo"
    demo_dir.mkdir()
    (demo_dir / "config.json").write_text("{}\n", encoding="utf-8", newline="\n")

    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    targets = ObjectiveVerifier(
        objective="Create phase6_demo/config.json and verify ./phase6_demo/config.json and config.json",
        security_policy=policy,
        expectations=[
            FileExpectation(path="phase6_demo\\config.json", action="create_file", expected_sha256=_sha("{}\n")),
        ],
        expected_outcomes=["Created phase6_demo/config.json", "Verified config.json"],
    )._extract_target_paths()

    assert targets == ["phase6_demo/config.json"]

    # When missing, only one failure entry is emitted (no duplicate errors)
    (demo_dir / "config.json").unlink()
    missing = ObjectiveVerifier(
        objective="Create phase6_demo/config.json and config.json",
        security_policy=policy,
        expectations=[],
        expected_outcomes=["phase6_demo\\config.json", "./phase6_demo/config.json"],
    ).verify()

    assert missing.status == VerificationStatus.FAILED
    config_failures = [item for item in missing.evidence if "config.json" in item]
    assert len(config_failures) == 1
    assert "phase6_demo/config.json" in config_failures[0]


def test_objective_verifier_rejects_path_traversal_attempts(tmp_path) -> None:
    """Path traversal references in objective or expectations fail security verification."""
    outside = tmp_path.parent / f"outside_{tmp_path.name}.txt"
    outside.write_text("do not touch", encoding="utf-8")
    try:
        policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))

        for bad_objective in (
            "Create ../outside.txt",
            "Create phase6_demo/../../outside.txt",
            "Create /tmp/outside.txt",
        ):
            res = ObjectiveVerifier(
                objective=bad_objective,
                security_policy=policy,
                expectations=[],
            ).verify()
            assert res.status == VerificationStatus.FAILED
            assert any("security boundary" in item.lower() for item in res.evidence)
    finally:
        outside.unlink(missing_ok=True)


class _ScriptedVerifyPlanner(AgentPlanner):
    """Deterministic multi-turn planner for orchestrator-to-verify_workspace tests."""

    def __init__(self, turns: list[PlannerTurn], on_before_turn=None) -> None:
        self._turns = list(turns)
        self._index = 0
        self._on_before_turn = on_before_turn

    def create_plan(self, *, objective: str, tools: list[ToolMetadata]) -> ExecutionPlan:
        return ExecutionPlan(
            summary=f"Execute objective: {objective[:60]}",
            steps=["Inspect or prepare workspace", "Read target files", "Verify results"],
        )

    def next_turn(
        self,
        *,
        objective: str,
        plan: ExecutionPlan,
        history: list[ConversationMessage],
        tools: list[ToolMetadata],
    ) -> PlannerTurn:
        if self._on_before_turn is not None:
            self._on_before_turn(self._index)
        turn = self._turns[self._index]
        self._index += 1
        return turn


def test_orchestrator_verify_workspace_create_three_nested_files_with_root_readme(tmp_path) -> None:
    """Create 3 nested files via orchestrator tools with root README.md present and run verify_workspace."""
    (tmp_path / "README.md").write_text("# Workspace Root\n", encoding="utf-8", newline="\n")

    settings = Settings(workspace_root=tmp_path, max_agent_steps=12, max_retries=2)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    planner = _ScriptedVerifyPlanner(
        [
            PlannerTurn(
                tool_calls=[
                    PlannedToolCall(
                        name="create_file",
                        arguments={"path": "phase6_demo/README.md", "content": "# Demo\n"},
                    ),
                    PlannedToolCall(
                        name="create_file",
                        arguments={"path": "phase6_demo/config.json", "content": '{"ok": true}\n'},
                    ),
                    PlannedToolCall(
                        name="create_file",
                        arguments={"path": "phase6_demo/tasks.txt", "content": "1. Verify\n"},
                    ),
                ]
            ),
            PlannerTurn(
                tool_calls=[
                    PlannedToolCall(name="list_files", arguments={"directory": "phase6_demo"}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/README.md"}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/config.json"}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/tasks.txt"}),
                ]
            ),
            PlannerTurn(is_complete=True, final_answer="Created and read all three nested files."),
        ]
    )

    result = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=planner,
    ).run(
        "Create a folder named `phase6_demo` containing `README.md`, `config.json`, "
        "and `tasks.txt`, then verify all three files exist on disk."
    )

    assert result.status == AgentState.COMPLETED
    assert result.verified is True
    verify_entries = [e for e in result.execution_log if e.action == "verify_workspace"]
    assert [e.status for e in verify_entries] == ["started", "passed"]
    assert result.verification_results
    assert result.verification_results[0].status == VerificationStatus.PASSED
    evidence_text = "\n".join(result.verification_results[0].evidence)
    assert "phase6_demo/README.md" in evidence_text
    assert "phase6_demo/config.json" in evidence_text
    assert "phase6_demo/tasks.txt" in evidence_text
    assert "does not exist on disk" not in evidence_text


def test_orchestrator_verify_workspace_readonly_inspect_phase6_demo(tmp_path) -> None:
    """Reproduce exact real-world read-only phase6_demo inspection run and verify_workspace passes."""
    (tmp_path / "README.md").write_text("# Root DevPilot\n", encoding="utf-8", newline="\n")
    demo_dir = tmp_path / "phase6_demo"
    demo_dir.mkdir()
    (demo_dir / "README.md").write_text("# Phase 6 Demo\n", encoding="utf-8", newline="\n")
    (demo_dir / "config.json").write_text('{"mode": "demo"}\n', encoding="utf-8", newline="\n")
    (demo_dir / "tasks.txt").write_text("task 1\n", encoding="utf-8", newline="\n")

    settings = Settings(workspace_root=tmp_path, max_agent_steps=12, max_retries=2)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    planner = _ScriptedVerifyPlanner(
        [
            PlannerTurn(
                tool_calls=[
                    PlannedToolCall(name="list_files", arguments={"directory": "."}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/README.md"}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/config.json"}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/tasks.txt"}),
                ]
            ),
            PlannerTurn(
                is_complete=True,
                final_answer="Inspected phase6_demo and confirmed README.md, config.json, and tasks.txt.",
            ),
        ]
    )

    objective = (
        "Inspect the existing phase6_demo folder. Confirm that README.md, config.json, "
        "and tasks.txt exist inside that folder. Read each file and independently verify "
        "each exact path on disk. Report each file's path, byte count, and verification "
        "result. Do not create, modify, or delete anything."
    )

    result = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=planner,
    ).run(objective)

    assert result.status == AgentState.COMPLETED
    assert result.verified is True
    assert result.modified_files == []
    verify_entries = [e for e in result.execution_log if e.action == "verify_workspace"]
    assert [e.status for e in verify_entries] == ["started", "passed"]
    assert result.verification_results
    assert result.verification_results[0].status == VerificationStatus.PASSED
    evidence_text = "\n".join(result.verification_results[0].evidence)
    assert "phase6_demo/README.md" in evidence_text
    assert "phase6_demo/config.json" in evidence_text
    assert "phase6_demo/tasks.txt" in evidence_text
    assert "does not exist on disk" not in evidence_text


def test_orchestrator_verify_workspace_fails_when_nested_file_missing_despite_root_file(tmp_path) -> None:
    """Missing phase6_demo/tasks.txt fails verify_workspace even when root tasks.txt exists."""
    (tmp_path / "README.md").write_text("# Root DevPilot\n", encoding="utf-8", newline="\n")
    (tmp_path / "tasks.txt").write_text("root decoy\n", encoding="utf-8", newline="\n")
    demo_dir = tmp_path / "phase6_demo"
    demo_dir.mkdir()
    (demo_dir / "README.md").write_text("# Phase 6 Demo\n", encoding="utf-8", newline="\n")
    (demo_dir / "config.json").write_text('{"mode": "demo"}\n', encoding="utf-8", newline="\n")

    settings = Settings(workspace_root=tmp_path, max_agent_steps=12, max_retries=2)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    planner = _ScriptedVerifyPlanner(
        [
            PlannerTurn(
                tool_calls=[
                    PlannedToolCall(name="list_files", arguments={"directory": "phase6_demo"}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/README.md"}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/config.json"}),
                ]
            ),
            PlannerTurn(
                is_complete=True,
                final_answer="Finished inspecting phase6_demo.",
            ),
        ]
    )

    objective = (
        "Inspect the existing phase6_demo folder. Confirm that README.md, config.json, "
        "and tasks.txt exist inside that folder. Read each file and independently verify "
        "each exact path on disk. Do not create, modify, or delete anything."
    )

    result = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=planner,
    ).run(objective)

    assert result.status == AgentState.FAILED
    assert result.verified is False
    verify_entries = [e for e in result.execution_log if e.action == "verify_workspace"]
    assert [e.status for e in verify_entries] == ["started", "partial"]
    assert result.verification_results
    assert result.verification_results[0].status == VerificationStatus.PARTIAL
    evidence_text = "\n".join(result.verification_results[0].evidence)
    assert "phase6_demo/tasks.txt" in evidence_text
    assert "does not exist on disk" in evidence_text


def test_orchestrator_verify_workspace_does_not_trust_prior_read_file_if_deleted(tmp_path) -> None:
    """verify_workspace re-checks actual disk state rather than trusting earlier read_file success."""
    demo_dir = tmp_path / "phase6_demo"
    demo_dir.mkdir()
    (demo_dir / "README.md").write_text("# Phase 6 Demo\n", encoding="utf-8", newline="\n")
    (demo_dir / "config.json").write_text('{"mode": "demo"}\n', encoding="utf-8", newline="\n")
    tasks_file = demo_dir / "tasks.txt"
    tasks_file.write_text("task 1\n", encoding="utf-8", newline="\n")

    settings = Settings(workspace_root=tmp_path, max_agent_steps=12, max_retries=2)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    def _delete_before_final_turn(turn_index: int) -> None:
        if turn_index == 1 and tasks_file.exists():
            tasks_file.unlink()

    planner = _ScriptedVerifyPlanner(
        [
            PlannerTurn(
                tool_calls=[
                    PlannedToolCall(name="list_files", arguments={"directory": "phase6_demo"}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/README.md"}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/config.json"}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/tasks.txt"}),
                ]
            ),
            PlannerTurn(
                is_complete=True,
                final_answer="All read_file calls succeeded earlier.",
            ),
        ],
        on_before_turn=_delete_before_final_turn,
    )

    objective = (
        "Inspect the existing phase6_demo folder. Confirm that README.md, config.json, "
        "and tasks.txt exist inside that folder. Read each file and independently verify "
        "each exact path on disk. Do not create, modify, or delete anything."
    )

    result = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=planner,
    ).run(objective)

    read_logs = [e for e in result.execution_log if e.action == "tool:read_file"]
    assert len(read_logs) == 3
    assert all(e.status == "succeeded" for e in read_logs)

    assert result.status == AgentState.FAILED
    assert result.verified is False
    verify_entries = [e for e in result.execution_log if e.action == "verify_workspace"]
    assert [e.status for e in verify_entries] == ["started", "partial"]
    assert result.verification_results
    assert result.verification_results[0].status == VerificationStatus.PARTIAL
    evidence_text = "\n".join(result.verification_results[0].evidence)
    assert "phase6_demo/tasks.txt" in evidence_text
    assert "does not exist on disk" in evidence_text


def test_orchestrator_verify_workspace_blocks_path_traversal(tmp_path) -> None:
    """Orchestrator tool execution and verify_workspace both block path traversal escapes."""
    outside = tmp_path.parent / f"outside_orch_{tmp_path.name}.txt"
    outside.write_text("secret outside", encoding="utf-8", newline="\n")
    try:
        settings = Settings(workspace_root=tmp_path, max_agent_steps=8, max_retries=2)
        policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
        registry = create_default_tool_registry(policy)

        planner = _ScriptedVerifyPlanner(
            [
                PlannerTurn(
                    tool_calls=[
                        PlannedToolCall(
                            name="read_file",
                            arguments={"path": f"../{outside.name}"},
                        )
                    ]
                ),
                PlannerTurn(is_complete=True, final_answer="Checked external file."),
            ]
        )

        result = AgentOrchestrator(
            settings=settings,
            tool_registry=registry,
            security_policy=policy,
            planner=planner,
        ).run(f"Inspect ../{outside.name} and verify its contents.")

        assert result.status == AgentState.FAILED
        assert result.verified is False
        read_entries = [e for e in result.execution_log if e.action == "tool:read_file"]
        assert read_entries and read_entries[0].status == "error"
        assert read_entries[0].details.get("error_code") == "WORKSPACE_BOUNDARY_VIOLATION"
        verify_entries = [e for e in result.execution_log if e.action == "verify_workspace"]
        assert [e.status for e in verify_entries] == ["started", "failed"]
        assert any(
            "security boundary" in item.lower()
            for item in result.verification_results[0].evidence
        )
    finally:
        outside.unlink(missing_ok=True)


def test_directory_hint_ignores_adjectives_new_existing_temporary_empty(tmp_path) -> None:
    """Adjectives such as new, existing, temporary, and empty must never become directory hints."""
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))

    # 1. "Inside a new folder named phase6_demo"
    demo_dir = tmp_path / "phase6_demo"
    demo_dir.mkdir()
    (demo_dir / "README.md").write_text("# Demo\n", encoding="utf-8", newline="\n")
    (demo_dir / "config.json").write_text('{"ok": true}\n', encoding="utf-8", newline="\n")
    (demo_dir / "tasks.txt").write_text("1. Check\n", encoding="utf-8", newline="\n")

    v_new = ObjectiveVerifier(
        objective=(
            "Inside a new folder named phase6_demo, create README.md, config.json, and tasks.txt."
        ),
        security_policy=policy,
    )
    assert v_new._extract_directory_hints() == ["phase6_demo"]
    assert v_new._extract_target_paths() == [
        "phase6_demo/README.md",
        "phase6_demo/config.json",
        "phase6_demo/tasks.txt",
    ]
    res_new = v_new.verify()
    assert res_new.status == VerificationStatus.PASSED
    assert "new/" not in "\n".join(res_new.evidence)

    # 2. "Inside the existing phase6_demo folder"
    v_existing = ObjectiveVerifier(
        objective="Inside the existing phase6_demo folder, inspect README.md and config.json.",
        security_policy=policy,
    )
    assert v_existing._extract_directory_hints() == ["phase6_demo"]
    assert v_existing._extract_target_paths() == [
        "phase6_demo/README.md",
        "phase6_demo/config.json",
    ]
    assert v_existing.verify().status == VerificationStatus.PASSED

    # 3. "Create files in a temporary folder named reports"
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    (reports_dir / "summary.md").write_text("# Report\n", encoding="utf-8", newline="\n")
    (reports_dir / "metrics.json").write_text("{}\n", encoding="utf-8", newline="\n")

    v_temp = ObjectiveVerifier(
        objective="Create files in a temporary folder named reports: summary.md and metrics.json.",
        security_policy=policy,
    )
    assert v_temp._extract_directory_hints() == ["reports"]
    assert v_temp._extract_target_paths() == ["reports/summary.md", "reports/metrics.json"]
    assert v_temp.verify().status == VerificationStatus.PASSED

    # 4. Ordinary English sentences with adjectives do not fabricate false directory hints
    (tmp_path / "notes.txt").write_text("notes\n", encoding="utf-8", newline="\n")
    (tmp_path / "summary.md").write_text("sum\n", encoding="utf-8", newline="\n")
    v_plain = ObjectiveVerifier(
        objective="Create notes.txt in an empty state and inspect summary.md in detail.",
        security_policy=policy,
    )
    assert v_plain._extract_directory_hints() == []
    assert v_plain._extract_target_paths() == ["notes.txt", "summary.md"]
    assert v_plain.verify().status == VerificationStatus.PASSED


def test_legitimate_directory_actually_named_new_and_multiple_hints(tmp_path) -> None:
    """Preserve directories explicitly named 'new' and multiple distinct directory hints."""
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))

    # A. Directory literally named 'new' (explicitly named and existing on disk)
    new_dir = tmp_path / "new"
    new_dir.mkdir()
    (new_dir / "README.md").write_text("# New Dir\n", encoding="utf-8", newline="\n")
    (new_dir / "config.json").write_text('{"dir": "new"}\n', encoding="utf-8", newline="\n")

    v_named_new = ObjectiveVerifier(
        objective="Inside a folder named new, create README.md and config.json.",
        security_policy=policy,
    )
    assert v_named_new._extract_directory_hints() == ["new"]
    assert v_named_new._extract_target_paths() == ["new/README.md", "new/config.json"]
    assert v_named_new.verify().status == VerificationStatus.PASSED

    v_existing_new = ObjectiveVerifier(
        objective="Inside the existing new folder, inspect README.md.",
        security_policy=policy,
    )
    assert v_existing_new._extract_directory_hints() == ["new"]
    assert v_existing_new.verify().status == VerificationStatus.PASSED

    # Even when a 'new' directory exists on disk, "a new folder named phase6_demo" picks phase6_demo only
    v_demo = ObjectiveVerifier(
        objective="Inside a new folder named phase6_demo, create README.md.",
        security_policy=policy,
    )
    assert v_demo._extract_directory_hints() == ["phase6_demo"]

    # B. Multiple legitimate directory hints resolved in textual order
    (tmp_path / "docs").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "docs" / "README.md").write_text("# Docs\n", encoding="utf-8", newline="\n")
    (tmp_path / "src" / "app.py").write_text("print('ok')\n", encoding="utf-8", newline="\n")

    v_multi = ObjectiveVerifier(
        objective="Inside folder docs create README.md and inside folder src create app.py.",
        security_policy=policy,
    )
    assert v_multi._extract_directory_hints() == ["docs", "src"]
    assert v_multi._extract_target_paths() == ["docs/README.md", "src/app.py"]
    assert v_multi.verify().status == VerificationStatus.PASSED


def test_orchestrator_exact_reproduction_inside_new_folder_named_phase6_demo(tmp_path) -> None:
    """Full orchestrator verification on the exact 'Inside a new folder named phase6_demo' prompt."""
    settings = Settings(workspace_root=tmp_path, max_agent_steps=12, max_retries=2)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    readme_text = "# Phase 6 Demo\n"
    config_text = '{"feature": "verified"}\n'
    tasks_text = "1. Verify paths\n"

    planner = _ScriptedVerifyPlanner(
        [
            PlannerTurn(
                tool_calls=[
                    PlannedToolCall(
                        name="create_file",
                        arguments={"path": "phase6_demo/README.md", "content": readme_text},
                    ),
                    PlannedToolCall(
                        name="create_file",
                        arguments={"path": "phase6_demo/config.json", "content": config_text},
                    ),
                    PlannedToolCall(
                        name="create_file",
                        arguments={"path": "phase6_demo/tasks.txt", "content": tasks_text},
                    ),
                ]
            ),
            PlannerTurn(
                tool_calls=[
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/README.md"}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/config.json"}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/tasks.txt"}),
                ]
            ),
            PlannerTurn(
                is_complete=True,
                final_answer=(
                    "Created and independently verified phase6_demo/README.md, "
                    "phase6_demo/config.json, and phase6_demo/tasks.txt."
                ),
            ),
        ]
    )

    objective = (
        "Inside a new folder named phase6_demo, create README.md, config.json, and tasks.txt. "
        "Read all three files and independently verify their exact paths and existence on disk. "
        "Report their paths and byte counts. Do not modify anything outside phase6_demo."
    )

    result = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=planner,
    ).run(objective)

    assert result.status == AgentState.COMPLETED
    assert result.verified is True
    assert result.verification_results
    assert result.verification_results[0].status == VerificationStatus.PASSED
    evidence_text = "\n".join(result.verification_results[0].evidence)
    assert "phase6_demo/README.md: verified on disk" in evidence_text
    assert "phase6_demo/config.json: verified on disk" in evidence_text
    assert "phase6_demo/tasks.txt: verified on disk" in evidence_text
    assert "new/" not in evidence_text
    assert "does not exist on disk" not in evidence_text
    assert not (tmp_path / "new").exists()


def test_pronoun_reference_resolution_phase6_demo_reports_and_new(tmp_path) -> None:
    """Resolve 'inside it', 'within it', and 'inside that folder' to the prior valid directory."""
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))

    # Case A: "Create a new folder named phase6_demo. Inside it, create ..."
    demo_dir = tmp_path / "phase6_demo"
    demo_dir.mkdir()
    (demo_dir / "README.md").write_text("# Demo\n", encoding="utf-8", newline="\n")
    (demo_dir / "config.json").write_text('{"ok": true}\n', encoding="utf-8", newline="\n")
    tasks_file = demo_dir / "tasks.txt"
    tasks_file.write_text("1. Check\n", encoding="utf-8", newline="\n")

    obj_a = "Create a new folder named phase6_demo. Inside it, create README.md, config.json, and tasks.txt."
    v_a = ObjectiveVerifier(objective=obj_a, security_policy=policy)
    assert v_a._extract_directory_hints() == ["phase6_demo"]
    assert v_a._extract_target_paths() == [
        "phase6_demo/README.md",
        "phase6_demo/config.json",
        "phase6_demo/tasks.txt",
    ]
    res_a = v_a.verify()
    assert res_a.status == VerificationStatus.PASSED
    assert "it/" not in "\n".join(res_a.evidence)

    # Case D: Missing nested file inside phase6_demo must still fail verification
    tasks_file.unlink()
    res_missing = ObjectiveVerifier(objective=obj_a, security_policy=policy).verify()
    assert res_missing.status != VerificationStatus.PASSED
    assert any("phase6_demo/tasks.txt" in item for item in res_missing.evidence)

    # Case B: "Create a folder named reports. Inside that folder, create summary.txt."
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    (reports_dir / "summary.txt").write_text("summary\n", encoding="utf-8", newline="\n")
    v_b = ObjectiveVerifier(
        objective="Create a folder named reports. Inside that folder, create summary.txt.",
        security_policy=policy,
    )
    assert v_b._extract_directory_hints() == ["reports"]
    assert v_b._extract_target_paths() == ["reports/summary.txt"]
    assert v_b.verify().status == VerificationStatus.PASSED

    # Case C: "Create a folder named new. Inside it, create notes.txt."
    new_dir = tmp_path / "new"
    new_dir.mkdir()
    (new_dir / "notes.txt").write_text("notes\n", encoding="utf-8", newline="\n")
    v_c = ObjectiveVerifier(
        objective="Create a folder named new. Inside it, create notes.txt.",
        security_policy=policy,
    )
    assert v_c._extract_directory_hints() == ["new"]
    assert v_c._extract_target_paths() == ["new/notes.txt"]
    assert v_c.verify().status == VerificationStatus.PASSED

    # Multi-directory chained pronouns resolve each reference to its nearest prior directory
    (tmp_path / "docs").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "docs" / "README.md").write_text("# Docs\n", encoding="utf-8", newline="\n")
    (tmp_path / "src" / "app.py").write_text("x = 1\n", encoding="utf-8", newline="\n")
    v_multi = ObjectiveVerifier(
        objective=(
            "Create a folder named docs and inside it create README.md. "
            "Then create a folder named src. Within it, create app.py."
        ),
        security_policy=policy,
    )
    assert v_multi._extract_directory_hints() == ["docs", "src"]
    assert v_multi._extract_target_paths() == ["docs/README.md", "src/app.py"]
    assert v_multi.verify().status == VerificationStatus.PASSED

    # Pronouns must never independently become directory names even without prior directories
    for bare_pronoun_obj in (
        "Create summary.txt inside it.",
        "Create notes.txt in that folder.",
        "Create a folder named it. Inside it, create notes.txt.",
    ):
        vp = ObjectiveVerifier(objective=bare_pronoun_obj, security_policy=policy)
        assert vp._extract_directory_hints() == []


def test_orchestrator_verify_workspace_with_inside_it_pronoun_reference(tmp_path) -> None:
    """Full orchestrator verification succeeds on 'Inside it' without fabricating it/ paths."""
    settings = Settings(workspace_root=tmp_path, max_agent_steps=12, max_retries=2)
    policy = SecurityPolicy(workspace_guard=WorkspaceGuard(tmp_path))
    registry = create_default_tool_registry(policy)

    planner = _ScriptedVerifyPlanner(
        [
            PlannerTurn(
                tool_calls=[
                    PlannedToolCall(
                        name="create_file",
                        arguments={"path": "phase6_demo/README.md", "content": "# Demo\n"},
                    ),
                    PlannedToolCall(
                        name="create_file",
                        arguments={"path": "phase6_demo/config.json", "content": '{"ok": true}\n'},
                    ),
                    PlannedToolCall(
                        name="create_file",
                        arguments={"path": "phase6_demo/tasks.txt", "content": "1. Verify\n"},
                    ),
                ]
            ),
            PlannerTurn(
                tool_calls=[
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/README.md"}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/config.json"}),
                    PlannedToolCall(name="read_file", arguments={"path": "phase6_demo/tasks.txt"}),
                ]
            ),
            PlannerTurn(
                is_complete=True,
                final_answer="Created README.md, config.json, and tasks.txt inside phase6_demo.",
            ),
        ]
    )

    result = AgentOrchestrator(
        settings=settings,
        tool_registry=registry,
        security_policy=policy,
        planner=planner,
    ).run(
        "Create a new folder named phase6_demo. Inside it, create README.md, config.json, and tasks.txt."
    )

    assert result.status == AgentState.COMPLETED
    assert result.verified is True
    assert result.verification_results
    assert result.verification_results[0].status == VerificationStatus.PASSED
    evidence_text = "\n".join(result.verification_results[0].evidence)
    assert "phase6_demo/README.md: verified on disk" in evidence_text
    assert "phase6_demo/config.json: verified on disk" in evidence_text
    assert "phase6_demo/tasks.txt: verified on disk" in evidence_text
    assert "it/" not in evidence_text
    assert not (tmp_path / "it").exists()



