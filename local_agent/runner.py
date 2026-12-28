"""Command execution and the outbound heartbeat loop."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable

from local_agent.client import AgentTransportError
from local_agent.config import AgentConfig, utc_now
from local_agent.paths import AgentPathError, list_folder

HEARTBEAT_INTERVAL_SECONDS = 15.0
SUPPORTED_TOOLS = {"list_files"}


class AgentCommandError(ValueError):
    """Raised when the server sends a command the agent does not allow."""


def execute_command(command: dict[str, Any], allowed_folder: str) -> dict[str, Any]:
    """Run the one harmless tool, after checking the path against the folder."""
    tool = str(command.get("tool") or "").strip()
    if tool not in SUPPORTED_TOOLS:
        raise AgentCommandError(f"Unsupported tool: {tool or '<empty>'}")
    arguments = command.get("arguments") or {}
    if not isinstance(arguments, dict):
        raise AgentCommandError("Command arguments must be an object.")
    requested = str(arguments.get("path", "."))
    entries = list_folder(allowed_folder, requested)
    return {"tool": tool, "path": requested, "entries": entries, "count": len(entries)}


def _sleep_with_stop(seconds: float, stop_flag: Path, sleep: Callable[[float], None]) -> None:
    """Sleep in short slices so `stop` takes effect quickly."""
    remaining = max(seconds, 0.0)
    while remaining > 0:
        if stop_flag.exists():
            return
        step = min(1.0, remaining)
        sleep(step)
        remaining -= step


def run_loop(
    *,
    config: AgentConfig,
    client: Any,
    stop_flag: Path,
    logger: logging.Logger,
    interval: float = HEARTBEAT_INTERVAL_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
    max_iterations: int | None = None,
) -> int:
    """Heartbeat, run any pending command, and repeat until stopped."""
    if stop_flag.exists():
        logger.info("Emergency stop flag is set; the agent will not start.")
        return 0

    iterations = 0
    while max_iterations is None or iterations < max_iterations:
        if stop_flag.exists():
            logger.info("Emergency stop flag is set; exiting before the next command.")
            return 0
        iterations += 1
        try:
            reply = client.heartbeat(config.device_token)
        except AgentTransportError as exc:
            logger.warning("Heartbeat failed: %s", exc)
            _sleep_with_stop(interval, stop_flag, sleep)
            continue

        config.record_heartbeat(utc_now())
        for command in reply.get("commands", []) or []:
            if stop_flag.exists():
                logger.info("Emergency stop flag is set; command not sent to the tool.")
                return 0
            logger.info("command received: %s", json.dumps(command, sort_keys=True))
            try:
                result = execute_command(command, config.allowed_folder)
            except (AgentCommandError, AgentPathError) as exc:
                logger.warning("command refused: %s", exc)
                continue
            logger.info("command result: %s", json.dumps(result, sort_keys=True))

        if max_iterations is not None and iterations >= max_iterations:
            break
        _sleep_with_stop(interval, stop_flag, sleep)
    return 0
