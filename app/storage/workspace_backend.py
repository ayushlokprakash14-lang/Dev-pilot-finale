"""Unified workspace filesystem abstraction supporting local disk and Postgres storage."""

from abc import ABC, abstractmethod
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from app.models.errors import ToolExecutionError, WorkspaceBoundaryError
from app.security.policy import SecurityPolicy

if TYPE_CHECKING:
    from app.storage.postgres_store import PostgresRunStore

SKIPPED_DIR_NAMES: frozenset[str] = frozenset(
    {".git", ".devpilot", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules"}
)
MAX_READ_BYTES = 512 * 1024


class FileStatInfo(BaseModel):
    """Normalized metadata for workspace file verification and context caching."""

    exists: bool
    is_file: bool = False
    is_dir: bool = False
    size_bytes: int = 0
    sha256: str | None = None
    revision_token: str | None = None


class WorkspaceBackend(ABC):
    """Backend interface decoupling workspace tools & verifiers from host filesystem specifics."""

    is_virtual: bool = False

    def __init__(self, security_policy: SecurityPolicy) -> None:
        self.security_policy = security_policy

    @property
    @abstractmethod
    def workspace_label(self) -> str:
        """Canonical workspace identifier recorded on sessions and API responses."""

    @abstractmethod
    def is_root_valid(self) -> bool:
        """Return True if the workspace root exists and is accessible."""

    @abstractmethod
    def dir_exists(self, rel_dir: str) -> bool:
        """Return True if a workspace-relative directory exists."""

    @abstractmethod
    def stat_path(self, rel_path: str) -> FileStatInfo:
        """Inspect current file/directory metadata directly from backing storage."""

    @abstractmethod
    def read_verified_file(self, rel_path: str) -> tuple[str, int, str]:
        """Read (utf8_text, size_bytes, sha256) directly from backing storage for verification."""

    @abstractmethod
    def list_files(
        self,
        directory: str = ".",
        *,
        recursive: bool = True,
        max_entries: int = 200,
    ) -> dict[str, Any]:
        """List files and subdirectories inside directory."""

    @abstractmethod
    def read_file(
        self,
        path: str,
        *,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> dict[str, Any]:
        """Read UTF-8 text lines from a file inside the workspace."""

    @abstractmethod
    def create_file(
        self,
        path: str,
        *,
        content: str,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Create (or overwrite) a UTF-8 file inside the workspace."""

    @abstractmethod
    def edit_file(
        self,
        path: str,
        *,
        target: str,
        replacement: str,
        replace_all: bool = False,
    ) -> dict[str, Any]:
        """Apply exact snippet replacement inside an existing workspace file."""

    @abstractmethod
    def delete_file(self, path: str) -> dict[str, Any]:
        """Delete an existing regular file inside the workspace."""


class LocalWorkspaceBackend(WorkspaceBackend):
    """Local filesystem WorkspaceBackend bounded by WorkspaceGuard."""

    is_virtual: bool = False

    @property
    def workspace_label(self) -> str:
        return str(self.security_policy.workspace_guard.workspace_root)

    def _resolve(self, candidate: str | Path) -> Path:
        return self.security_policy.validate_workspace_path(candidate)

    def is_root_valid(self) -> bool:
        root = self.security_policy.workspace_guard.workspace_root
        return isinstance(root, Path) and root.exists() and root.is_dir()

    def dir_exists(self, rel_dir: str) -> bool:
        if not rel_dir or rel_dir.startswith("..") or rel_dir.startswith("/"):
            return False
        root = self.security_policy.workspace_guard.workspace_root
        try:
            return (root / rel_dir).is_dir()
        except OSError:
            return False

    def stat_path(self, rel_path: str) -> FileStatInfo:
        resolved = self._resolve(rel_path)
        if not resolved.exists():
            return FileStatInfo(exists=False)
        if resolved.is_dir():
            return FileStatInfo(exists=True, is_dir=True)
        if not resolved.is_file():
            return FileStatInfo(exists=True)
        stat = resolved.stat()
        return FileStatInfo(
            exists=True,
            is_file=True,
            size_bytes=stat.st_size,
            revision_token=f"{stat.st_mtime_ns}:{stat.st_size}",
        )

    def read_verified_file(self, rel_path: str) -> tuple[str, int, str]:
        resolved = self._resolve(rel_path)
        raw_bytes = resolved.read_bytes()
        text = raw_bytes.decode("utf-8")
        return text, resolved.stat().st_size, hashlib.sha256(raw_bytes).hexdigest()

    def list_files(
        self,
        directory: str = ".",
        *,
        recursive: bool = True,
        max_entries: int = 200,
    ) -> dict[str, Any]:
        target_dir = self._resolve(directory)
        if not target_dir.exists():
            raise ToolExecutionError(
                f"Directory does not exist: {directory}",
                details={"directory": directory},
            )
        if not target_dir.is_dir():
            raise ToolExecutionError(
                f"Path is not a directory: {directory}",
                details={"directory": directory},
            )

        entries: list[dict[str, Any]] = []
        truncated = False

        def walk(current_dir: Path) -> None:
            nonlocal truncated
            if truncated:
                return
            for item in sorted(current_dir.iterdir(), key=lambda p: p.name.lower()):
                if len(entries) >= max_entries:
                    truncated = True
                    return
                if item.name in SKIPPED_DIR_NAMES and item.is_dir():
                    continue
                try:
                    resolved_item = self.security_policy.workspace_guard.resolve_path(item)
                except WorkspaceBoundaryError:
                    continue
                if self.security_policy.is_protected_path(resolved_item):
                    continue
                if item.is_symlink() and not resolved_item.exists():
                    continue

                is_dir = resolved_item.is_dir()
                rel_path = self.security_policy.workspace_guard.relative_posix(resolved_item)
                entries.append(
                    {
                        "path": rel_path,
                        "type": "dir" if is_dir else "file",
                        "size_bytes": None if is_dir else resolved_item.stat().st_size,
                    }
                )
                if is_dir and recursive and not item.is_symlink():
                    walk(resolved_item)

        walk(target_dir)
        return {
            "directory": self.security_policy.workspace_guard.relative_posix(target_dir),
            "entries": entries,
            "total_returned": len(entries),
            "truncated": truncated,
        }

    def read_file(
        self,
        path: str,
        *,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> dict[str, Any]:
        target = self._resolve(path)
        if not target.exists():
            raise ToolExecutionError(
                f"File does not exist: {path}",
                details={"path": path},
            )
        if not target.is_file():
            raise ToolExecutionError(
                f"Path is not a regular file: {path}",
                details={"path": path},
            )
        if target.stat().st_size > MAX_READ_BYTES:
            raise ToolExecutionError(
                f"File exceeds maximum readable size ({MAX_READ_BYTES} bytes).",
                details={"path": path},
            )

        try:
            raw_text = target.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ToolExecutionError(
                f"File is not valid UTF-8 text: {path}",
                details={"path": path},
            ) from exc

        return _format_line_slice(
            rel_path=self.security_policy.workspace_guard.relative_posix(target),
            raw_text=raw_text,
            start_line=start_line,
            end_line=end_line,
        )

    def create_file(
        self,
        path: str,
        *,
        content: str,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        target = self._resolve(path)
        existed = target.exists()
        if existed:
            if target.is_dir():
                raise ToolExecutionError(
                    f"Target path is a directory: {path}",
                    details={"path": path},
                )
            if not overwrite:
                raise ToolExecutionError(
                    f"File already exists: {path}. Use edit_file or set overwrite=true.",
                    details={"path": path},
                )

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")
        return {
            "path": self.security_policy.workspace_guard.relative_posix(target),
            "bytes_written": len(content.encode("utf-8")),
            "created": not existed,
            "overwritten": existed,
        }

    def edit_file(
        self,
        path: str,
        *,
        target: str,
        replacement: str,
        replace_all: bool = False,
    ) -> dict[str, Any]:
        target_path = self._resolve(path)
        if not target_path.exists():
            raise ToolExecutionError(
                f"File does not exist: {path}",
                details={"path": path},
            )
        if not target_path.is_file():
            raise ToolExecutionError(
                f"Path is not a regular file: {path}",
                details={"path": path},
            )
        try:
            original = target_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ToolExecutionError(
                f"File is not valid UTF-8 text: {path}",
                details={"path": path},
            ) from exc

        updated, replacements = _apply_exact_replacement(
            path=path,
            original=original,
            target=target,
            replacement=replacement,
            replace_all=replace_all,
        )
        target_path.write_text(updated, encoding="utf-8", newline="\n")
        return {
            "path": self.security_policy.workspace_guard.relative_posix(target_path),
            "replacements": replacements,
        }

    def delete_file(self, path: str) -> dict[str, Any]:
        target_path = self._resolve(path)
        if not target_path.exists():
            raise ToolExecutionError(
                f"File does not exist: {path}",
                details={"path": path},
            )
        if not target_path.is_file():
            raise ToolExecutionError(
                f"Path is not a regular file: {path}",
                details={"path": path},
            )
        rel_path = self.security_policy.workspace_guard.relative_posix(target_path)
        target_path.unlink()
        return {"path": rel_path, "deleted": True}


class PostgresWorkspaceBackend(WorkspaceBackend):
    """Durable PostgreSQL-backed virtual WorkspaceBackend for Vercel serverless runtime."""

    is_virtual: bool = True

    def __init__(
        self,
        *,
        run_store: "PostgresRunStore",
        workspace_id: str,
        security_policy: SecurityPolicy,
    ) -> None:
        super().__init__(security_policy)
        self.run_store = run_store
        self.workspace_id = workspace_id
        self.run_store.ensure_workspace(workspace_id)

    @property
    def workspace_label(self) -> str:
        return f"/workspaces/{self.workspace_id}"

    def _validate(self, candidate: str) -> str:
        return self.security_policy.validate_virtual_path(candidate)

    def is_root_valid(self) -> bool:
        self.run_store.ensure_workspace(self.workspace_id)
        return True

    def dir_exists(self, rel_dir: str) -> bool:
        try:
            rel = self._validate(rel_dir)
        except Exception:
            return False
        if rel == ".":
            return True
        prefix = f"{rel}/"
        return any(
            str(row["path"]).startswith(prefix)
            for row in self.run_store.list_workspace_files(self.workspace_id)
        )

    def stat_path(self, rel_path: str) -> FileStatInfo:
        rel = self._validate(rel_path)
        if rel == ".":
            return FileStatInfo(exists=True, is_dir=True)
        row = self.run_store.get_workspace_file(self.workspace_id, rel)
        if row is not None:
            return FileStatInfo(
                exists=True,
                is_file=True,
                size_bytes=int(row["size_bytes"]),
                sha256=str(row["sha256"]),
                revision_token=f"{row['revision']}:{row['size_bytes']}",
            )
        prefix = f"{rel}/"
        if any(
            str(item["path"]).startswith(prefix)
            for item in self.run_store.list_workspace_files(self.workspace_id)
        ):
            return FileStatInfo(exists=True, is_dir=True)
        return FileStatInfo(exists=False)

    def read_verified_file(self, rel_path: str) -> tuple[str, int, str]:
        rel = self._validate(rel_path)
        row = self.run_store.get_workspace_file(self.workspace_id, rel)
        if row is None:
            raise FileNotFoundError(rel_path)
        return str(row["content"]), int(row["size_bytes"]), str(row["sha256"])

    def list_files(
        self,
        directory: str = ".",
        *,
        recursive: bool = True,
        max_entries: int = 200,
    ) -> dict[str, Any]:
        rel_dir = self._validate(directory)
        rows = self.run_store.list_workspace_files(self.workspace_id)
        file_by_path = {str(r["path"]): r for r in rows}

        if rel_dir != ".":
            if rel_dir in file_by_path:
                raise ToolExecutionError(
                    f"Path is not a directory: {directory}",
                    details={"directory": directory},
                )
            prefix = f"{rel_dir}/"
            if not any(p.startswith(prefix) for p in file_by_path):
                raise ToolExecutionError(
                    f"Directory does not exist: {directory}",
                    details={"directory": directory},
                )
        else:
            prefix = ""

        dirs: set[str] = set()
        files: dict[str, int] = {}
        for full_path, row in file_by_path.items():
            if prefix and not full_path.startswith(prefix):
                continue
            rel_to_dir = full_path[len(prefix) :] if prefix else full_path
            parts = rel_to_dir.split("/")
            if any(part in SKIPPED_DIR_NAMES for part in parts[:-1]):
                continue
            if len(parts) == 1:
                files[full_path] = int(row["size_bytes"])
            else:
                if recursive:
                    for idx in range(1, len(parts)):
                        sub_rel = "/".join(parts[:idx])
                        dirs.add(f"{prefix}{sub_rel}")
                    files[full_path] = int(row["size_bytes"])
                else:
                    dirs.add(f"{prefix}{parts[0]}")

        combined: list[dict[str, Any]] = []
        for d in sorted(dirs, key=str.lower):
            combined.append({"path": d, "type": "dir", "size_bytes": None})
        for f, sz in sorted(files.items(), key=lambda item: item[0].lower()):
            combined.append({"path": f, "type": "file", "size_bytes": sz})

        # Match tree-ordered alphabetical sort (directory components ordered segment-by-segment)
        combined.sort(key=lambda e: tuple(part.lower() for part in e["path"].split("/")))
        truncated = len(combined) > max_entries
        entries = combined[:max_entries]
        return {
            "directory": rel_dir,
            "entries": entries,
            "total_returned": len(entries),
            "truncated": truncated,
        }

    def read_file(
        self,
        path: str,
        *,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> dict[str, Any]:
        rel = self._validate(path)
        row = self.run_store.get_workspace_file(self.workspace_id, rel)
        if row is None:
            if self.dir_exists(rel):
                raise ToolExecutionError(
                    f"Path is not a regular file: {path}",
                    details={"path": path},
                )
            raise ToolExecutionError(
                f"File does not exist: {path}",
                details={"path": path},
            )
        if int(row["size_bytes"]) > MAX_READ_BYTES:
            raise ToolExecutionError(
                f"File exceeds maximum readable size ({MAX_READ_BYTES} bytes).",
                details={"path": path},
            )
        return _format_line_slice(
            rel_path=rel,
            raw_text=str(row["content"]),
            start_line=start_line,
            end_line=end_line,
        )

    def create_file(
        self,
        path: str,
        *,
        content: str,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        rel = self._validate(path)
        if rel == ".":
            raise ToolExecutionError(
                f"Target path is a directory: {path}",
                details={"path": path},
            )
        raw_bytes = content.encode("utf-8")
        if len(raw_bytes) > MAX_READ_BYTES:
            raise ToolExecutionError(
                f"File exceeds maximum allowed size ({MAX_READ_BYTES} bytes).",
                details={"path": path},
            )

        rows = self.run_store.list_workspace_files(self.workspace_id)
        existing_paths = {str(r["path"]) for r in rows}

        # Check directory collision
        if any(p.startswith(f"{rel}/") for p in existing_paths):
            raise ToolExecutionError(
                f"Target path is a directory: {path}",
                details={"path": path},
            )
        # Check parent path is not already a regular file
        parts = rel.split("/")
        for idx in range(1, len(parts)):
            parent_candidate = "/".join(parts[:idx])
            if parent_candidate in existing_paths:
                raise ToolExecutionError(
                    f"Parent path is a regular file, not a directory: {parent_candidate}",
                    details={"path": path},
                )

        existed = rel in existing_paths
        if existed and not overwrite:
            raise ToolExecutionError(
                f"File already exists: {path}. Use edit_file or set overwrite=true.",
                details={"path": path},
            )

        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        self.run_store.upsert_workspace_file(
            self.workspace_id,
            rel,
            content=content,
            size_bytes=len(raw_bytes),
            sha256=sha256,
        )
        return {
            "path": rel,
            "bytes_written": len(raw_bytes),
            "created": not existed,
            "overwritten": existed,
        }

    def edit_file(
        self,
        path: str,
        *,
        target: str,
        replacement: str,
        replace_all: bool = False,
    ) -> dict[str, Any]:
        rel = self._validate(path)
        row = self.run_store.get_workspace_file(self.workspace_id, rel)
        if row is None:
            if self.dir_exists(rel):
                raise ToolExecutionError(
                    f"Path is not a regular file: {path}",
                    details={"path": path},
                )
            raise ToolExecutionError(
                f"File does not exist: {path}",
                details={"path": path},
            )

        updated, replacements = _apply_exact_replacement(
            path=path,
            original=str(row["content"]),
            target=target,
            replacement=replacement,
            replace_all=replace_all,
        )
        raw_bytes = updated.encode("utf-8")
        self.run_store.upsert_workspace_file(
            self.workspace_id,
            rel,
            content=updated,
            size_bytes=len(raw_bytes),
            sha256=hashlib.sha256(raw_bytes).hexdigest(),
        )
        return {"path": rel, "replacements": replacements}

    def delete_file(self, path: str) -> dict[str, Any]:
        rel = self._validate(path)
        if self.dir_exists(rel):
            raise ToolExecutionError(
                f"Path is not a regular file: {path}",
                details={"path": path},
            )
        deleted = self.run_store.delete_workspace_file(self.workspace_id, rel)
        if not deleted:
            raise ToolExecutionError(
                f"File does not exist: {path}",
                details={"path": path},
            )
        return {"path": rel, "deleted": True}


def _format_line_slice(
    *,
    rel_path: str,
    raw_text: str,
    start_line: int,
    end_line: int | None,
) -> dict[str, Any]:
    lines = raw_text.splitlines()
    total_lines = len(lines)
    start_idx = start_line - 1
    end_idx = end_line if end_line is not None else total_lines
    selected_lines = lines[start_idx:end_idx]
    return {
        "path": rel_path,
        "start_line": start_line,
        "end_line": min(end_idx, total_lines),
        "total_lines": total_lines,
        "content": "\n".join(selected_lines),
    }


def _apply_exact_replacement(
    *,
    path: str,
    original: str,
    target: str,
    replacement: str,
    replace_all: bool,
) -> tuple[str, int]:
    match_count = original.count(target)
    if match_count == 0:
        raise ToolExecutionError(
            f"Target snippet not found in file: {path}",
            details={"path": path},
        )
    if match_count > 1 and not replace_all:
        raise ToolExecutionError(
            f"Target snippet matched {match_count} times in {path}; "
            "provide more surrounding context or set replace_all=true.",
            details={"path": path, "matches": match_count},
        )
    if replace_all:
        return original.replace(target, replacement), match_count
    return original.replace(target, replacement, 1), 1
