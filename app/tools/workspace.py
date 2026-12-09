"""Validated workspace filesystem tools gated by SecurityPolicy and WorkspaceGuard."""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator

from app.models.errors import ToolExecutionError, WorkspaceBoundaryError
from app.security.policy import RiskLevel, SecurityPolicy
from app.tools.registry import BaseTool, ToolRegistry

_SKIPPED_DIR_NAMES: frozenset[str] = frozenset(
    {".git", ".devpilot", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules"}
)
_MAX_READ_BYTES = 512 * 1024


class WorkspaceTool(BaseTool):
    """Base class for tools operating inside a WorkspaceGuard boundary."""

    def __init__(self, security_policy: SecurityPolicy) -> None:
        self.security_policy = security_policy

    def execute(self, args: BaseModel) -> dict[str, Any]:
        """Execute with the instance's configured SecurityPolicy."""
        return self.execute_with_policy(args, self.security_policy)

    def execute_with_policy(
        self, args: BaseModel, security_policy: SecurityPolicy
    ) -> dict[str, Any]:
        """Execute tool logic using an explicit SecurityPolicy."""
        raise NotImplementedError

    @staticmethod
    def _resolve_path(candidate: str, policy: SecurityPolicy) -> Path:
        """Resolve and authorize a workspace path through SecurityPolicy."""
        return policy.validate_workspace_path(candidate)


class ListFilesInput(BaseModel):
    """Arguments for listing workspace files and directories."""

    directory: str = Field(default=".", description="Relative directory inside the workspace.")
    recursive: bool = Field(default=True, description="Whether to traverse subdirectories.")
    max_entries: int = Field(
        default=200,
        ge=1,
        le=1000,
        description="Maximum number of entries to return.",
    )


class ListFilesTool(WorkspaceTool):
    """List files and directories inside the workspace safely."""

    name = "list_files"
    description = "List files and subdirectories inside the configured project workspace."
    risk_level = RiskLevel.LOW
    input_schema = ListFilesInput

    def execute_with_policy(
        self, args: BaseModel, security_policy: SecurityPolicy
    ) -> dict[str, Any]:
        validated = ListFilesInput.model_validate(args)
        target_dir = self._resolve_path(validated.directory, security_policy)

        if not target_dir.exists():
            raise ToolExecutionError(
                f"Directory does not exist: {validated.directory}",
                details={"directory": validated.directory},
            )
        if not target_dir.is_dir():
            raise ToolExecutionError(
                f"Path is not a directory: {validated.directory}",
                details={"directory": validated.directory},
            )

        entries: list[dict[str, Any]] = []
        truncated = False

        def walk(current_dir: Path) -> None:
            nonlocal truncated
            if truncated:
                return
            for item in sorted(current_dir.iterdir(), key=lambda p: p.name.lower()):
                if len(entries) >= validated.max_entries:
                    truncated = True
                    return
                if item.name in _SKIPPED_DIR_NAMES and item.is_dir():
                    continue
                try:
                    resolved_item = security_policy.workspace_guard.resolve_path(item)
                except WorkspaceBoundaryError:
                    # Skip symlinks pointing outside the workspace boundary.
                    continue
                if security_policy.is_protected_path(resolved_item):
                    continue
                if item.is_symlink() and not resolved_item.exists():
                    # Ignore broken symlinks safely rather than failing directory listing.
                    continue

                is_dir = resolved_item.is_dir()
                rel_path = security_policy.workspace_guard.relative_posix(resolved_item)
                entries.append(
                    {
                        "path": rel_path,
                        "type": "dir" if is_dir else "file",
                        "size_bytes": None if is_dir else resolved_item.stat().st_size,
                    }
                )
                if is_dir and validated.recursive and not item.is_symlink():
                    walk(resolved_item)

        walk(target_dir)
        return {
            "directory": security_policy.workspace_guard.relative_posix(target_dir),
            "entries": entries,
            "total_returned": len(entries),
            "truncated": truncated,
        }


class ReadFileInput(BaseModel):
    """Arguments for reading a UTF-8 file inside the workspace."""

    path: str = Field(min_length=1, description="Relative path to the target file.")
    start_line: int = Field(default=1, ge=1, description="1-based inclusive start line.")
    end_line: int | None = Field(default=None, ge=1, description="Optional 1-based inclusive end line.")

    @model_validator(mode="after")
    def validate_line_range(self) -> "ReadFileInput":
        """Ensure end_line is not smaller than start_line when provided."""
        if self.end_line is not None and self.end_line < self.start_line:
            raise ValueError("end_line must be greater than or equal to start_line.")
        return self


class ReadFileTool(WorkspaceTool):
    """Read UTF-8 text content from a file inside the workspace."""

    name = "read_file"
    description = "Read UTF-8 text content (or a line range) from a workspace file."
    risk_level = RiskLevel.LOW
    input_schema = ReadFileInput

    def execute_with_policy(
        self, args: BaseModel, security_policy: SecurityPolicy
    ) -> dict[str, Any]:
        validated = ReadFileInput.model_validate(args)
        target = self._resolve_path(validated.path, security_policy)

        if not target.exists():
            raise ToolExecutionError(
                f"File does not exist: {validated.path}",
                details={"path": validated.path},
            )
        if not target.is_file():
            raise ToolExecutionError(
                f"Path is not a regular file: {validated.path}",
                details={"path": validated.path},
            )
        if target.stat().st_size > _MAX_READ_BYTES:
            raise ToolExecutionError(
                f"File exceeds maximum readable size ({_MAX_READ_BYTES} bytes).",
                details={"path": validated.path},
            )

        try:
            raw_text = target.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ToolExecutionError(
                f"File is not valid UTF-8 text: {validated.path}",
                details={"path": validated.path},
            ) from exc

        lines = raw_text.splitlines()
        total_lines = len(lines)
        start_idx = validated.start_line - 1
        end_idx = validated.end_line if validated.end_line is not None else total_lines
        selected_lines = lines[start_idx:end_idx]

        return {
            "path": security_policy.workspace_guard.relative_posix(target),
            "start_line": validated.start_line,
            "end_line": min(end_idx, total_lines),
            "total_lines": total_lines,
            "content": "\n".join(selected_lines),
        }


class CreateFileInput(BaseModel):
    """Arguments for creating a file inside the workspace."""

    path: str = Field(min_length=1, description="Relative path for the new file.")
    content: str = Field(description="UTF-8 text content to write to the file.")
    overwrite: bool = Field(
        default=False,
        description="Set true to overwrite if the target file already exists.",
    )


class CreateFileTool(WorkspaceTool):
    """Create a new file (or explicitly overwrite one) inside the workspace."""

    name = "create_file"
    description = "Create a new UTF-8 file inside the workspace, creating parent directories if needed."
    risk_level = RiskLevel.MEDIUM
    input_schema = CreateFileInput

    def execute_with_policy(
        self, args: BaseModel, security_policy: SecurityPolicy
    ) -> dict[str, Any]:
        validated = CreateFileInput.model_validate(args)
        target = self._resolve_path(validated.path, security_policy)

        existed = target.exists()
        if existed:
            if target.is_dir():
                raise ToolExecutionError(
                    f"Target path is a directory: {validated.path}",
                    details={"path": validated.path},
                )
            if not validated.overwrite:
                raise ToolExecutionError(
                    f"File already exists: {validated.path}. Use edit_file or set overwrite=true.",
                    details={"path": validated.path},
                )

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(validated.content, encoding="utf-8", newline="\n")

        return {
            "path": security_policy.workspace_guard.relative_posix(target),
            "bytes_written": len(validated.content.encode("utf-8")),
            "created": not existed,
            "overwritten": existed,
        }


class EditFileInput(BaseModel):
    """Arguments for targeted text replacement inside an existing workspace file."""

    path: str = Field(min_length=1, description="Relative path to the existing file.")
    target: str = Field(min_length=1, description="Exact existing text snippet to replace.")
    replacement: str = Field(description="Replacement text.")
    replace_all: bool = Field(
        default=False,
        description="Replace all matching occurrences when true; otherwise require a unique match.",
    )


class EditFileTool(WorkspaceTool):
    """Edit an existing UTF-8 file inside the workspace via exact snippet replacement."""

    name = "edit_file"
    description = "Replace an exact text snippet inside an existing workspace file."
    risk_level = RiskLevel.MEDIUM
    input_schema = EditFileInput

    def execute_with_policy(
        self, args: BaseModel, security_policy: SecurityPolicy
    ) -> dict[str, Any]:
        validated = EditFileInput.model_validate(args)
        target_path = self._resolve_path(validated.path, security_policy)

        if not target_path.exists():
            raise ToolExecutionError(
                f"File does not exist: {validated.path}",
                details={"path": validated.path},
            )
        if not target_path.is_file():
            raise ToolExecutionError(
                f"Path is not a regular file: {validated.path}",
                details={"path": validated.path},
            )

        try:
            original = target_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ToolExecutionError(
                f"File is not valid UTF-8 text: {validated.path}",
                details={"path": validated.path},
            ) from exc

        match_count = original.count(validated.target)
        if match_count == 0:
            raise ToolExecutionError(
                f"Target snippet not found in file: {validated.path}",
                details={"path": validated.path},
            )
        if match_count > 1 and not validated.replace_all:
            raise ToolExecutionError(
                f"Target snippet matched {match_count} times in {validated.path}; "
                "provide more surrounding context or set replace_all=true.",
                details={"path": validated.path, "matches": match_count},
            )

        if validated.replace_all:
            updated = original.replace(validated.target, validated.replacement)
            replacements = match_count
        else:
            updated = original.replace(validated.target, validated.replacement, 1)
            replacements = 1

        target_path.write_text(updated, encoding="utf-8", newline="\n")

        return {
            "path": security_policy.workspace_guard.relative_posix(target_path),
            "replacements": replacements,
        }


class DeleteFileInput(BaseModel):
    """Arguments for deleting an existing regular file inside the workspace."""

    path: str = Field(min_length=1, description="Relative path to the file to delete.")


class DeleteFileTool(WorkspaceTool):
    """Delete an existing regular file inside the workspace (HIGH risk; gated on approval)."""

    name = "delete_file"
    description = (
        "Delete an existing regular file inside the workspace. "
        "High-risk operation requiring explicit user approval."
    )
    risk_level = RiskLevel.HIGH
    input_schema = DeleteFileInput

    def execute_with_policy(
        self, args: BaseModel, security_policy: SecurityPolicy
    ) -> dict[str, Any]:
        validated = DeleteFileInput.model_validate(args)
        target_path = self._resolve_path(validated.path, security_policy)

        if not target_path.exists():
            raise ToolExecutionError(
                f"File does not exist: {validated.path}",
                details={"path": validated.path},
            )
        if not target_path.is_file():
            raise ToolExecutionError(
                f"Path is not a regular file: {validated.path}",
                details={"path": validated.path},
            )

        rel_path = security_policy.workspace_guard.relative_posix(target_path)
        target_path.unlink()
        return {"path": rel_path, "deleted": True}


def create_default_tool_registry(security_policy: SecurityPolicy) -> ToolRegistry:
    """Create a ToolRegistry populated with standard workspace tools."""
    registry = ToolRegistry(security_policy=security_policy)
    for tool_cls in (
        ListFilesTool,
        ReadFileTool,
        CreateFileTool,
        EditFileTool,
        DeleteFileTool,
    ):
        registry.register(tool_cls(security_policy))
    return registry
