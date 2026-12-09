"""Security policy contracts, workspace containment, and secret redaction."""

from enum import StrEnum
from pathlib import Path
import re

from app.models.errors import SecurityViolationError, WorkspaceBoundaryError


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

    def resolve_path(self, candidate: str | Path) -> Path:
        """Resolve a relative or absolute path and ensure it remains inside workspace_root."""
        raw_str = self._validate_raw_path_syntax(candidate)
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


class SecurityPolicy:
    """Evaluates whether an operation is allowed, gated on approval, or denied."""

    # Explicit command allowlist foundation; unrestricted shell execution is prohibited.
    DEFAULT_ALLOWED_COMMANDS: frozenset[str] = frozenset(
        {"pytest", "python", "uvicorn", "playwright", "git"}
    )

    def __init__(
        self,
        *,
        workspace_guard: WorkspaceGuard,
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

    def is_protected_path(self, resolved_path: Path) -> bool:
        """Return True if the resolved workspace path targets sensitive files or VCS internals."""
        rel = resolved_path.relative_to(self.workspace_guard.workspace_root)
        # Strip trailing spaces/dots to block Windows normalization tricks like '.env.' or '.git '.
        normalized_parts = [part.rstrip(" .").lower() for part in rel.parts]
        if any(part in _PROTECTED_DIR_NAMES for part in normalized_parts):
            return True
        name = resolved_path.name.rstrip(" .").lower()
        if (name == ".env" or name.startswith(".env.")) and name not in _ALLOWED_ENV_TEMPLATES:
            return True
        return False

    def validate_workspace_path(self, candidate: str | Path) -> Path:
        """Resolve a path within workspace_root and block protected secret/VCS paths."""
        resolved = self.workspace_guard.resolve_path(candidate)
        if self.is_protected_path(resolved):
            raise SecurityViolationError(
                "Access to protected environment or VCS files is prohibited.",
                details={"requested_path": self.workspace_guard.relative_posix(resolved)},
            )
        return resolved

    def validate_command_executable(self, executable: str) -> str:
        """Ensure only explicitly allowlisted executables can be invoked."""
        normalized = Path(executable).name.lower()
        if normalized not in self.allowed_commands:
            raise SecurityViolationError(
                "Command executable is not permitted by security policy.",
                details={"executable": executable},
            )
        return normalized
