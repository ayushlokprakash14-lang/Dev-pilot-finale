"""Command line entry point for the DeskPilot local agent."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import logging
from pathlib import Path
import platform as platform_module
import socket
import sys
import time

from local_agent.client import AgentClient, AgentTransportError
from local_agent.config import (
    AgentConfig,
    DEFAULT_SERVER_URL,
    config_path,
    log_path,
    stop_flag_path,
    utc_now,
)
from local_agent.runner import HEARTBEAT_INTERVAL_SECONDS, run_loop

OFFLINE_AFTER_SECONDS = 60


class _UtcFormatter(logging.Formatter):
    """Format log timestamps in UTC."""

    converter = time.gmtime


def build_logger(log_file: Path) -> logging.Logger:
    """Create a file logger that timestamps every command and result."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("deskpilot.agent")
    logger.setLevel(logging.INFO)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setFormatter(
        _UtcFormatter("%(asctime)sZ | %(levelname)s | %(message)s", "%Y-%m-%dT%H:%M:%S")
    )
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def _default_device_name() -> str:
    try:
        hostname = socket.gethostname().strip()
    except OSError:
        hostname = ""
    return hostname[:64] or "deskpilot-device"


def _pair(args: argparse.Namespace) -> int:
    folder = Path(args.folder).expanduser()
    if not folder.is_dir():
        print(f"Folder does not exist: {folder}", file=sys.stderr)
        return 2
    client = AgentClient(args.server or DEFAULT_SERVER_URL)
    try:
        reply = client.pair(
            code=str(args.code).strip(),
            device_name=args.name or _default_device_name(),
            platform=args.platform or platform_module.system() or "unknown",
        )
    except AgentTransportError as exc:
        print(f"Pairing failed: {exc}", file=sys.stderr)
        return 1
    config = AgentConfig(
        device_id=str(reply["device_id"]),
        device_token=str(reply["device_token"]),
        server_url=client.server_url,
        allowed_folder=str(folder.resolve()),
        device_name=args.name or _default_device_name(),
        platform=args.platform or platform_module.system() or "unknown",
        paired_at=utc_now().isoformat(),
    )
    config.save()
    flag = stop_flag_path()
    if flag.exists():
        flag.unlink()
    print(f"Paired device {config.device_id}")
    print(f"Server: {config.server_url}")
    print(f"Allowed folder: {config.allowed_folder}")
    return 0


def _run(args: argparse.Namespace) -> int:
    try:
        config = AgentConfig.load()
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    logger = build_logger(log_path())
    logger.info("agent starting: device_id=%s server=%s", config.device_id, config.server_url)
    try:
        code = run_loop(
            config=config,
            client=AgentClient(config.server_url),
            stop_flag=stop_flag_path(),
            logger=logger,
            interval=args.interval,
        )
    except KeyboardInterrupt:
        logger.info("agent interrupted by the user")
        return 0
    logger.info("agent stopped")
    return code


def _stop(_args: argparse.Namespace) -> int:
    flag = stop_flag_path()
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.write_text(utc_now().isoformat(), encoding="utf-8")
    print(f"Emergency stop flag set: {flag}")
    print("The agent exits before running any further command.")
    return 0


def _status(_args: argparse.Namespace) -> int:
    try:
        config = AgentConfig.load()
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    online = False
    if config.last_heartbeat:
        try:
            last = datetime.fromisoformat(config.last_heartbeat)
            if last.tzinfo is None:
                last = last.replace(tzinfo=timezone.utc)
            online = (utc_now() - last).total_seconds() <= OFFLINE_AFTER_SECONDS
        except ValueError:
            online = False
    print(f"Device id: {config.device_id}")
    print(f"Server URL: {config.server_url}")
    print(f"Allowed folder: {config.allowed_folder}")
    print(f"Online: {'yes' if online else 'no'}")
    print(f"Emergency stop: {'set' if stop_flag_path().exists() else 'clear'}")
    print(f"Config file: {config_path()}")
    print(f"Log file: {log_path()}")
    if config.last_heartbeat:
        print(f"Last heartbeat: {config.last_heartbeat}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with the four supported commands."""
    parser = argparse.ArgumentParser(
        prog="deskpilot-agent",
        description="Outbound-only DeskPilot agent for one approved folder.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    pair_parser = subparsers.add_parser("pair", help="Pair this PC with a short-lived code.")
    pair_parser.add_argument("code", help="6-digit pairing code from the DevPilot dashboard.")
    pair_parser.add_argument(
        "--folder", default=str(Path.cwd()), help="Folder the agent may list (default: current)."
    )
    pair_parser.add_argument("--server", default=None, help="DevPilot server URL (HTTPS).")
    pair_parser.add_argument("--name", default="", help="Device name shown in the dashboard.")
    pair_parser.add_argument("--platform", default="", help="Platform label (default: detected).")
    pair_parser.set_defaults(func=_pair)

    run_parser = subparsers.add_parser("run", help="Start the outbound heartbeat loop.")
    run_parser.add_argument(
        "--interval",
        type=float,
        default=HEARTBEAT_INTERVAL_SECONDS,
        help="Seconds between heartbeats (default: 15).",
    )
    run_parser.set_defaults(func=_run)

    stop_parser = subparsers.add_parser("stop", help="Set the emergency-stop flag.")
    stop_parser.set_defaults(func=_stop)

    status_parser = subparsers.add_parser("status", help="Show device id, server, folder, state.")
    status_parser.set_defaults(func=_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
