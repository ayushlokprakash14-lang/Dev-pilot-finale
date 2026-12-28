"""Tests for the standalone deskpilot-agent package and its path policy."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

from local_agent import cli
from local_agent.config import AgentConfig, stop_flag_path
from local_agent.paths import AgentPathError, list_folder, resolve_in_folder
from local_agent.runner import AgentCommandError, execute_command, run_loop


def _paired_config(folder: Path) -> AgentConfig:
    return AgentConfig(
        device_id="device-1",
        device_token="token-1",
        server_url="https://devpilot.example",
        allowed_folder=str(folder),
        device_name="laptop",
        platform="Windows",
    )


def _logger(tmp_path: Path) -> logging.Logger:
    logger = logging.getLogger("tests.deskpilot.agent")
    logger.handlers.clear()
    logger.addHandler(logging.FileHandler(tmp_path / "test-agent.log", encoding="utf-8"))
    logger.setLevel(logging.INFO)
    return logger


def test_local_agent_rejects_parent_traversal(tmp_path) -> None:
    """`..` segments never reach the filesystem."""
    (tmp_path / "allowed").mkdir()

    with pytest.raises(AgentPathError):
        resolve_in_folder(tmp_path / "allowed", "../outside")


def test_local_agent_rejects_absolute_path_outside_folder(tmp_path) -> None:
    """An absolute path outside the approved folder is refused."""
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()

    with pytest.raises(AgentPathError):
        resolve_in_folder(allowed, str(outside))


def test_local_agent_rejects_symlink_pointing_outside_folder(tmp_path) -> None:
    """A symlink inside the folder that points outside the folder is refused."""
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    link = allowed / "link"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks are not available on this platform.")

    with pytest.raises(AgentPathError):
        resolve_in_folder(allowed, "link")
    with pytest.raises(AgentPathError):
        execute_command(
            {"tool": "list_files", "arguments": {"path": "link"}}, str(allowed)
        )


def test_local_agent_lists_only_the_allowed_folder(tmp_path) -> None:
    """The one tool lists the approved folder and nothing else."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    (allowed / "b.txt").write_text("b", encoding="utf-8")
    (allowed / "a.txt").write_text("a", encoding="utf-8")

    assert list_folder(allowed, ".") == ["a.txt", "b.txt"]
    result = execute_command(
        {"tool": "list_files", "arguments": {"path": "."}}, str(allowed)
    )
    assert result["entries"] == ["a.txt", "b.txt"]


def test_local_agent_refuses_unknown_tool(tmp_path) -> None:
    """Only list_files is supported; any other tool is refused."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()

    with pytest.raises(AgentCommandError):
        execute_command({"tool": "run_shell", "arguments": {"path": "."}}, str(allowed))


def test_local_agent_does_not_run_after_emergency_stop(tmp_path, monkeypatch) -> None:
    """With the stop flag set the loop exits before any heartbeat or command."""
    monkeypatch.setenv("DESKPILOT_AGENT_HOME", str(tmp_path / "home"))
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    flag = stop_flag_path()
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.write_text("stop", encoding="utf-8")

    class _Client:
        def __init__(self) -> None:
            self.calls = 0

        def heartbeat(self, _token: str) -> dict:
            self.calls += 1
            return {"commands": [{"id": "1", "tool": "list_files", "arguments": {}}]}

    client = _Client()
    code = run_loop(
        config=_paired_config(allowed),
        client=client,
        stop_flag=flag,
        logger=_logger(tmp_path),
        interval=0.0,
    )

    assert code == 0
    assert client.calls == 0


def test_stop_command_writes_the_emergency_flag(tmp_path, monkeypatch) -> None:
    """`deskpilot-agent stop` creates the flag file the loop checks."""
    monkeypatch.setenv("DESKPILOT_AGENT_HOME", str(tmp_path / "home"))

    exit_code = cli.main(["stop"])

    assert exit_code == 0
    assert stop_flag_path().exists()


def test_status_reports_an_unpaired_device(tmp_path, monkeypatch, capsys) -> None:
    """`status` explains how to pair when no configuration exists."""
    monkeypatch.setenv("DESKPILOT_AGENT_HOME", str(tmp_path / "home"))

    exit_code = cli.main(["status"])

    assert exit_code == 2
    assert "not paired" in capsys.readouterr().err
