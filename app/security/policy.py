"""Security policy contracts, workspace containment, and secret redaction."""

from enum import StrEnum
import os
from pathlib import Path, PurePosixPath
import posixpath
import re

from app.models.errors import DevPilotError, SecurityViolationError, WorkspaceBoundaryError


class RiskLevel(StrEnum):
    """Risk classification for tools and operations."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class OperationDecision(StrEnum):
    """Authorization outcome returned by the security policy."""

    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


_ALLOWED_ENV_TEMPLATES: frozenset[str] = frozenset({".env.example", ".env.sample", ".env.template"})
_PROTECTED_DIR_NAMES: frozenset[str] = frozenset({".git", ".devpilot"})
_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?([^\s'\"]{8,})['\"]?"
)
_GOOGLE_API_KEY_RE = re.compile(r"AIza[0-9A-Za-z\-_]{20,}")
_BEARER_TOKEN_RE = re.compile(r"(?i)(Bearer\s+)[^\s'\"]{8,}")
_URL_KEY_PARAM_RE = re.compile(r"(?i)([?&](?:key|api_key|token)=)[^\s&'\"]+")


def redact_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Redact known secret values and common API key patterns from text."""
    redacted = text
    for secret in extra_secrets:
        if secret and len(secret) >= 4:
            redacted = redacted.replace(secret, "[REDACTED]")
    redacted = _GOOGLE_API_KEY_RE.sub("[REDACTED_API_KEY]", redacted)
    redacted = _BEARER_TOKEN_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _URL_KEY_PARAM_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _SECRET_ASSIGNMENT_RE.sub(r"\1=[REDACTED]", redacted)
    return redacted


class WorkspaceGuard:
    """Restricts all filesystem paths to the configured workspace root."""

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root.expanduser().resolve()

    @property
    def workspace_label(self) -> str:
        """Return canonical display identifier for this workspace."""
        return str(self.workspace_root)

    @staticmethod
    def _validate_raw_path_syntax(candidate: str | Path) -> str:
        raw_str = str(candidate)
        if "\x00" in raw_str:
            raise WorkspaceBoundaryError(
                "Path contains invalid null-byte sequence.",
            )
        # Disallow NTFS Alternate Data Streams or extra colons after optional Windows drive prefix.
        colon_check = raw_str[2:] if len(raw_str) >= 2 and raw_str[0].isalpha() and raw_str[1] == ":" else raw_str
        if ":" in colon_check:
            raise WorkspaceBoundaryError(
                "Path contains disallowed stream or device syntax.",
            )
        return raw_str

    @staticmethod
    def _validate_cross_platform_path_shape(raw_str: str) -> None:
        """Reject traversal and foreign absolute forms when treating / and \\ as separators."""
        normalized = raw_str.replace("\\", "/")
        segments = [segment for segment in normalized.split("/") if segment not in ("", ".")]
        if ".." in segments:
            raise WorkspaceBoundaryError(
                "Path escapes the configured workspace boundary.",
                details={"requested_path": raw_str if not normalized.startswith("/") else "<external>"},
            )
        # UNC share paths (\\server\share) normalize to //server/share.
        if normalized.startswith("//"):
            raise WorkspaceBoundaryError(
                "Path escapes the configured workspace boundary.",
                details={"requested_path": "<external>"},
            )
        # Windows drive-letter absolute paths (C:\ or C:/) are external to this host.
        if re.fullmatch(r"[A-Za-z]:([/].*)?", normalized):
            raise WorkspaceBoundaryError(
                "Path escapes the configured workspace boundary.",
                details={"requested_path": "<external>"},
            )

    def resolve_path(self, candidate: str | Path) -> Path:
        """Resolve a relative or absolute path and ensure it remains inside workspace_root."""
        raw_str = self._validate_raw_path_syntax(candidate)
        self._validate_cross_platform_path_shape(raw_str)
        raw_path = Path(raw_str)
        try:
            resolved = (
                raw_path.resolve()
                if raw_path.is_absolute()
                else (self.workspace_root / raw_path).resolve()
            )
        except (OSError, ValueError) as exc:
            raise WorkspaceBoundaryError(
                "Invalid filesystem path within workspace.",
            ) from exc

        try:
            resolved.relative_to(self.workspace_root)
        except ValueError as exc:
            raise WorkspaceBoundaryError(
                "Path escapes the configured workspace boundary.",
                details={"requested_path": raw_str if not raw_path.is_absolute() else "<external>"},
            ) from exc
        return resolved

    def relative_posix(self, resolved_path: Path) -> str:
        """Return a normalized workspace-relative POSIX path string."""
        rel = resolved_path.relative_to(self.workspace_root)
        return "." if str(rel) == "." else rel.as_posix()


_VIRTUAL_WORKSPACE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def validate_virtual_workspace_id(candidate: str | Path) -> str:
    """Validate and normalize a logical workspace identifier for virtual cloud workspaces."""
    if not isinstance(candidate, (str, Path)):
        raise DevPilotError(
            "Workspace path must be a string identifier or path.",
            error_code="INVALID_WORKSPACE_PATH",
            status_code=400,
        )
    cleaned = str(candidate).strip().replace("\\", "/")
    if not cleaned:
        raise DevPilotError(
            "Workspace path must not be blank.",
            error_code="INVALID_WORKSPACE_PATH",
            status_code=400,
        )
    WorkspaceGuard._validate_raw_path_syntax(cleaned)
    raw_parts = [p for p in cleaned.split("/") if p]
    if ".." in raw_parts:
        raise WorkspaceBoundaryError(
            "Workspace path must not contain traversal segments ('..')."
        )
    if cleaned.startswith("/"):
        if cleaned == "/workspaces":
            raise DevPilotError(
                "Workspace name is required after /workspaces/.",
                error_code="INVALID_WORKSPACE_PATH",
                status_code=400,
            )
        if not cleaned.startswith("/workspaces/"):
            raise WorkspaceBoundaryError(
                "External host paths are not permitted in cloud workspace mode."
            )
        cleaned = cleaned[len("/workspaces/") :]

    cleaned = cleaned.strip("/")
    if "/" in cleaned or not _VIRTUAL_WORKSPACE_ID_RE.fullmatch(cleaned):
        raise DevPilotError(
            "Cloud workspace must be a valid name or '/workspaces/<name>' identifier.",
            error_code="INVALID_WORKSPACE_PATH",
            status_code=400,
        )
    lowered = cleaned.rstrip(" .").lower()
    if lowered in _PROTECTED_DIR_NAMES or lowered == ".env" or lowered.startswith(".env."):
        raise SecurityViolationError(
            "Workspace root cannot be a protected environment or internal directory."
        )
    return cleaned


class VirtualWorkspaceGuard:
    """Lexical path-containment guard for DB/object-backed cloud workspaces."""

    def __init__(self, workspace_id: str) -> None:
        self.workspace_id = validate_virtual_workspace_id(workspace_id)
        self.workspace_root = PurePosixPath(f"/workspaces/{self.workspace_id}")

    @property
    def workspace_label(self) -> str:
        """Return canonical virtual workspace display identifier."""
        return f"/workspaces/{self.workspace_id}"

    def resolve_path(self, candidate: str | Path) -> PurePosixPath:
        """Resolve a candidate path cleanly inside the virtual POSIX root without host access."""
        rel = self.resolve_virtual_relative(candidate)
        return self.workspace_root if rel == "." else self.workspace_root / rel

    def resolve_virtual_relative(self, candidate: str | Path) -> str:
        """Normalize a relative workspace path and block traversal, ADS, and external escapes."""
        raw_str = WorkspaceGuard._validate_raw_path_syntax(candidate).strip().replace("\\", "/")
        if not raw_str or raw_str == ".":
            return "."

        if ".." in raw_str.split("/"):
            raise WorkspaceBoundaryError(
                "Path escapes the configured workspace boundary.",
                details={"requested_path": raw_str if not raw_str.startswith("/") else "<external>"},
            )

        prefix = self.workspace_label
        if raw_str == prefix:
            return "."
        if raw_str.startswith(f"{prefix}/"):
            raw_str = raw_str[len(prefix) + 1 :]
        elif raw_str.startswith("/") or (len(raw_str) >= 2 and raw_str[0].isalpha() and raw_str[1] == ":"):
            raise WorkspaceBoundaryError(
                "Path escapes the configured workspace boundary.",
                details={"requested_path": "<external>"},
            )

        while raw_str.startswith("./"):
            raw_str = raw_str[2:]
        if not raw_str or raw_str == ".":
            return "."
        normalized = posixpath.normpath(raw_str)
        if normalized == ".":
            return "."
        if normalized.startswith("..") or normalized.startswith("/"):
            raise WorkspaceBoundaryError(
                "Path escapes the configured workspace boundary.",
                details={"requested_path": raw_str},
            )
        return normalized

    def relative_posix(self, resolved_path: Path | PurePosixPath | str) -> str:
        """Return normalized workspace-relative POSIX string for a virtual path."""
        if isinstance(resolved_path, str):
            return self.resolve_virtual_relative(resolved_path)
        if isinstance(resolved_path, PurePosixPath):
            if resolved_path == self.workspace_root:
                return "."
            return resolved_path.relative_to(self.workspace_root).as_posix()
        return self.resolve_virtual_relative(resolved_path.as_posix())


class SecurityPolicy:
    """Evaluates whether an operation is allowed, gated on approval, or denied."""

    # Explicit command allowlist foundation; unrestricted shell execution is prohibited.
    DEFAULT_ALLOWED_COMMANDS: frozenset[str] = frozenset(
        {"pytest", "python", "uvicorn", "playwright", "git"}
    )

    def __init__(
        self,
        *,
        workspace_guard: WorkspaceGuard | VirtualWorkspaceGuard,
        require_approval_for_risky_ops: bool = True,
        allowed_commands: frozenset[str] | None = None,
    ) -> None:
        self.workspace_guard = workspace_guard
        self.require_approval_for_risky_ops = require_approval_for_risky_ops
        self.allowed_commands = allowed_commands or self.DEFAULT_ALLOWED_COMMANDS

    def evaluate_risk(self, risk_level: RiskLevel) -> OperationDecision:
        """Return authorization decision for a given risk level."""
        if risk_level == RiskLevel.CRITICAL:
            return OperationDecision.DENY
        if risk_level == RiskLevel.HIGH and self.require_approval_for_risky_ops:
            return OperationDecision.REQUIRE_APPROVAL
        return OperationDecision.ALLOW

    @staticmethod
    def _is_protected_parts(parts: tuple[str, ...] | list[str]) -> bool:
        """Check normalized path components against protected VCS and env files."""
        normalized_parts = [part.rstrip(" .").lower() for part in parts if part and part != "."]
        if any(part in _PROTECTED_DIR_NAMES for part in normalized_parts):
            return True
        if normalized_parts:
            name = normalized_parts[-1]
            if (name == ".env" or name.startswith(".env.")) and name not in _ALLOWED_ENV_TEMPLATES:
                return True
        return False

    def is_protected_path(self, resolved_path: Path | PurePosixPath) -> bool:
        """Return True if the resolved workspace path targets sensitive files or VCS internals."""
        rel = resolved_path.relative_to(self.workspace_guard.workspace_root)
        return self._is_protected_parts(rel.parts)

    def is_protected_relative_path(self, rel_posix: str) -> bool:
        """Return True if a workspace-relative POSIX path targets protected files."""
        if not rel_posix or rel_posix == ".":
            return False
        return self._is_protected_parts(rel_posix.split("/"))

    def validate_workspace_path(self, candidate: str | Path) -> Path:
        """Resolve a path within workspace_root and block protected secret/VCS paths."""
        if isinstance(self.workspace_guard, VirtualWorkspaceGuard):
            raise SecurityViolationError(
                "Local filesystem path resolution is disabled in virtual cloud workspace mode."
            )
        resolved = self.workspace_guard.resolve_path(candidate)
        if self.is_protected_path(resolved):
            raise SecurityViolationError(
                "Access to protected environment or VCS files is prohibited.",
                details={"requested_path": self.workspace_guard.relative_posix(resolved)},
            )
        return resolved

    def validate_virtual_path(self, candidate: str | Path) -> str:
        """Resolve a relative POSIX path for either virtual or local workspace policies."""
        if isinstance(self.workspace_guard, VirtualWorkspaceGuard):
            rel = self.workspace_guard.resolve_virtual_relative(candidate)
            if self.is_protected_relative_path(rel):
                raise SecurityViolationError(
                    "Access to protected environment or VCS files is prohibited.",
                    details={"requested_path": rel},
                )
            return rel
        resolved = self.validate_workspace_path(candidate)
        return self.workspace_guard.relative_posix(resolved)

    def validate_command_executable(self, executable: str) -> str:
        """Ensure only explicitly allowlisted executables can be invoked."""
        normalized = Path(executable).name.lower()
        if normalized not in self.allowed_commands:
            raise SecurityViolationError(
                "Command executable is not permitted by security policy.",
                details={"executable": executable},
            )
        return normalized


def validate_workspace_directory(candidate: str | Path) -> Path:
    """Validate and canonicalize a candidate workspace root directory path."""
    if isinstance(candidate, Path):
        cleaned: str | Path = candidate
    elif isinstance(candidate, str):
        cleaned = candidate.strip()
        if not cleaned:
            raise DevPilotError(
                "Workspace path must not be blank.",
                error_code="INVALID_WORKSPACE_PATH",
                status_code=400,
            )
    else:
        raise DevPilotError(
            "Workspace path must be a string path.",
            error_code="INVALID_WORKSPACE_PATH",
            status_code=400,
        )

    raw_str = WorkspaceGuard._validate_raw_path_syntax(cleaned)
    raw_path = Path(raw_str)

    if ".." in raw_path.parts:
        raise WorkspaceBoundaryError(
            "Workspace path must not contain traversal segments ('..')."
        )

    if not raw_path.is_absolute():
        raise DevPilotError(
            "Workspace path must be an absolute directory path.",
            error_code="INVALID_WORKSPACE_PATH",
            status_code=400,
        )

    try:
        is_symlink = raw_path.is_symlink()
    except OSError:
        is_symlink = False
    if is_symlink:
        raise WorkspaceBoundaryError(
            "Workspace path must reference a real directory, not a symbolic link."
        )

    try:
        resolved = raw_path.resolve(strict=True)
    except FileNotFoundError as exc:
        raise DevPilotError(
            "Workspace directory does not exist.",
            error_code="INVALID_WORKSPACE_PATH",
            status_code=400,
        ) from exc
    except (OSError, RuntimeError) as exc:
        raise DevPilotError(
            "Workspace path could not be resolved.",
            error_code="INVALID_WORKSPACE_PATH",
            status_code=400,
        ) from exc

    if not resolved.is_dir():
        raise DevPilotError(
            "Workspace path must point to an existing directory.",
            error_code="INVALID_WORKSPACE_PATH",
            status_code=400,
        )

    normalized_parts = [part.rstrip(" .").lower() for part in resolved.parts if part]
    if any(
        part in _PROTECTED_DIR_NAMES or part == ".env" or part.startswith(".env.")
        for part in normalized_parts
    ):
        raise SecurityViolationError(
            "Workspace root cannot be inside a protected environment or internal directory."
        )

    try:
        with os.scandir(resolved) as entries:
            next(entries, None)
    except OSError as exc:
        raise DevPilotError(
            "Workspace directory is not accessible.",
            error_code="INVALID_WORKSPACE_PATH",
            status_code=400,
        ) from exc

    return resolved
