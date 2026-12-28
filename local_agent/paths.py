"""Path checks for the single harmless tool: list files in the approved folder."""

from __future__ import annotations

from pathlib import Path
import os


class AgentPathError(ValueError):
    """Raised when a requested path is outside the user-approved folder."""


def resolve_in_folder(folder: str | Path, requested: str) -> Path:
    """Resolve a requested path and prove it stays inside the approved folder.

    Rejects empty paths, `..` segments, absolute paths outside the folder, and
    symlinks that point outside the folder.
    """
    if not requested or not str(requested).strip():
        raise AgentPathError("Path must not be empty.")
    if "\x00" in str(requested):
        raise AgentPathError("Path contains an invalid character.")

    root = Path(folder).expanduser()
    if not root.is_dir():
        raise AgentPathError(f"Approved folder does not exist: {root}")
    root = root.resolve(strict=True)

    candidate = Path(str(requested))
    if ".." in candidate.parts:
        raise AgentPathError("Parent directory segments are not allowed.")

    if candidate.is_absolute():
        resolved = candidate.resolve(strict=False)
    else:
        resolved = (root / candidate).resolve(strict=False)

    if resolved != root and root not in resolved.parents:
        raise AgentPathError(f"Path is outside the approved folder: {requested}")
    return resolved


def list_folder(folder: str | Path, requested: str, *, limit: int = 200) -> list[str]:
    """List one directory inside the approved folder, sorted and bounded."""
    target = resolve_in_folder(folder, requested)
    if not target.is_dir():
        raise AgentPathError(f"Path is not a directory: {requested}")
    names = sorted(os.listdir(target), key=str.lower)
    return names[:limit]
