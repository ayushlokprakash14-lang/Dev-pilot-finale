"""Automated verification and evidence-backed workspace checks."""

from abc import ABC, abstractmethod
from enum import StrEnum
import hashlib
from typing import Any

from pydantic import BaseModel, Field

from app.models.errors import DevPilotError
from app.security.policy import SecurityPolicy


class VerificationStatus(StrEnum):
    """Outcome of a verification check."""

    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


class VerificationResult(BaseModel):
    """Evidence-backed verification summary produced from real tool output or disk state."""

    check_name: str
    status: VerificationStatus
    exit_code: int | None = None
    summary: str
    evidence: list[str] = Field(default_factory=list)


class FileExpectation(BaseModel):
    """Expected workspace disk state produced by executed file tools."""

    path: str
    action: str  # "create_file" | "edit_file" | "delete_file"
    expected_substring: str | None = None
    expected_min_bytes: int | None = None
    expected_sha256: str | None = None


class BaseVerifier(ABC):
    """Interface for test runners and verification checks (pytest, playwright, etc.)."""

    @abstractmethod
    def verify(self) -> VerificationResult:
        """Run verification and return observed evidence."""


class WorkspaceFileVerifier(BaseVerifier):
    """Verify actual workspace filesystem state against executed file operations."""

    def __init__(
        self,
        *,
        security_policy: SecurityPolicy,
        expectations: list[FileExpectation] | None = None,
    ) -> None:
        self.security_policy = security_policy
        self.expectations = expectations or []

    def verify(self) -> VerificationResult:
        """Inspect actual files on disk inside WorkspaceGuard and verify expectations."""
        root = self.security_policy.workspace_guard.workspace_root
        if not root.exists() or not root.is_dir():
            return VerificationResult(
                check_name="workspace_file_verification",
                status=VerificationStatus.FAILED,
                summary="Configured workspace root does not exist or is not a directory.",
                evidence=[f"Missing workspace root: {root.name or 'workspace'}"],
            )

        if not self.expectations:
            return VerificationResult(
                check_name="workspace_file_verification",
                status=VerificationStatus.PASSED,
                summary="Verified workspace root is accessible; no file mutations were requested.",
                evidence=[f"Workspace root verified: {root.name}"],
            )

        # Collapse multiple edits to the same path while tracking all assertions in order.
        latest_action_by_path: dict[str, FileExpectation] = {}
        edit_substrings_by_path: dict[str, list[str]] = {}
        for exp in self.expectations:
            latest_action_by_path[exp.path] = exp
            if exp.action == "delete_file":
                edit_substrings_by_path.pop(exp.path, None)
            elif exp.action == "create_file":
                edit_substrings_by_path[exp.path] = []
            elif exp.action == "edit_file" and exp.expected_substring:
                edit_substrings_by_path.setdefault(exp.path, []).append(
                    exp.expected_substring
                )

        evidence: list[str] = []
        failures: list[str] = []

        for rel_path, latest in latest_action_by_path.items():
            try:
                resolved = self.security_policy.validate_workspace_path(rel_path)
            except DevPilotError as exc:
                failures.append(f"{rel_path}: security validation failed ({exc.message})")
                continue

            if latest.action == "delete_file":
                if resolved.exists():
                    failures.append(f"{rel_path}: expected file to be deleted, but it still exists.")
                else:
                    evidence.append(f"{rel_path}: confirmed deleted from workspace.")
                continue

            if not resolved.exists() or not resolved.is_file():
                failures.append(f"{rel_path}: expected file is missing on disk.")
                continue

            try:
                content = resolved.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                failures.append(f"{rel_path}: unable to read UTF-8 file ({exc}).")
                continue

            size_bytes = resolved.stat().st_size
            if latest.expected_min_bytes is not None and size_bytes < latest.expected_min_bytes:
                failures.append(
                    f"{rel_path}: expected at least {latest.expected_min_bytes} bytes, found {size_bytes}."
                )
                continue

            if latest.expected_sha256 is not None:
                actual_sha256 = hashlib.sha256(resolved.read_bytes()).hexdigest()
                if actual_sha256 != latest.expected_sha256:
                    failures.append(
                        f"{rel_path}: file content on disk does not match created content."
                    )
                    continue

            required_substrings = edit_substrings_by_path.get(rel_path, [])
            missing_substrings = [s for s in required_substrings if s not in content]
            if missing_substrings:
                failures.append(
                    f"{rel_path}: edited snippet not found on disk after execution."
                )
                continue

            evidence.append(f"{rel_path}: verified on disk ({size_bytes} bytes).")

        if failures:
            return VerificationResult(
                check_name="workspace_file_verification",
                status=VerificationStatus.FAILED,
                summary=f"Workspace verification failed for {len(failures)} file check(s).",
                evidence=failures + evidence,
            )

        return VerificationResult(
            check_name="workspace_file_verification",
            status=VerificationStatus.PASSED,
            summary=f"Verified {len(latest_action_by_path)} modified workspace path(s) on disk.",
            evidence=evidence,
        )


def summarize_verification(results: list[VerificationResult]) -> dict[str, Any]:
    """Produce a concise status summary across verification results."""
    if not results:
        return {"overall": VerificationStatus.SKIPPED.value, "passed": 0, "failed": 0}
    passed = sum(1 for r in results if r.status == VerificationStatus.PASSED)
    failed = sum(1 for r in results if r.status == VerificationStatus.FAILED)
    overall = (
        VerificationStatus.FAILED.value if failed > 0 else VerificationStatus.PASSED.value
    )
    return {"overall": overall, "passed": passed, "failed": failed}
