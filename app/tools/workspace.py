"""Validated workspace filesystem tools delegated cleanly through WorkspaceBackend."""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator

from app.security.policy import RiskLevel, SecurityPolicy
from app.storage.workspace_backend import (
    MAX_READ_BYTES as _MAX_READ_BYTES,
    SKIPPED_DIR_NAMES as _SKIPPED_DIR_NAMES,
    LocalWorkspaceBackend,
    WorkspaceBackend,
)
from app.tools.registry import BaseTool, ToolRegistry


class WorkspaceTool(BaseTool):
    """Base class for tools operating through a WorkspaceBackend and SecurityPolicy."""

    def __init__(
        self,
        security_policy: SecurityPolicy,
        *,
        workspace_backend: WorkspaceBackend | None = None,
    ) -> None:
        self.security_policy = security_policy
        self.workspace_backend = workspace_backend

    def _resolve_backend(self, security_policy: SecurityPolicy) -> WorkspaceBackend:
        if (
            self.workspace_backend is not None
            and security_policy is self.security_policy
        ):
            return self.workspace_backend
        return LocalWorkspaceBackend(security_policy)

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
        """Resolve and authorize a local workspace path through SecurityPolicy."""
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
        backend = self._resolve_backend(security_policy)
        return backend.list_files(
            validated.directory,
            recursive=validated.recursive,
            max_entries=validated.max_entries,
        )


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
        backend = self._resolve_backend(security_policy)
        return backend.read_file(
            validated.path,
            start_line=validated.start_line,
            end_line=validated.end_line,
        )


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
        backend = self._resolve_backend(security_policy)
        return backend.create_file(
            validated.path,
            content=validated.content,
            overwrite=validated.overwrite,
        )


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
        backend = self._resolve_backend(security_policy)
        return backend.edit_file(
            validated.path,
            target=validated.target,
            replacement=validated.replacement,
            replace_all=validated.replace_all,
        )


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
        backend = self._resolve_backend(security_policy)
        return backend.delete_file(validated.path)


def create_default_tool_registry(
    security_policy: SecurityPolicy,
    *,
    workspace_backend: WorkspaceBackend | None = None,
) -> ToolRegistry:
    """Create a ToolRegistry populated with standard workspace tools."""
    registry = ToolRegistry(security_policy=security_policy)
    for tool_cls in (
        ListFilesTool,
        ReadFileTool,
        CreateFileTool,
        EditFileTool,
        DeleteFileTool,
    ):
        registry.register(
            tool_cls(security_policy, workspace_backend=workspace_backend)
        )
    return registry
