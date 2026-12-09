"""Foundational contracts for automated verification and evidence collection."""

from abc import ABC, abstractmethod
from enum import StrEnum

from pydantic import BaseModel, Field


class VerificationStatus(StrEnum):
    """Outcome of a verification check."""

    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


class VerificationResult(BaseModel):
    """Evidence-backed verification summary produced from real tool output."""

    check_name: str
    status: VerificationStatus
    exit_code: int | None = None
    summary: str
    evidence: list[str] = Field(default_factory=list)


class BaseVerifier(ABC):
    """Interface for test runners and verification checks (pytest, playwright, etc.)."""

    @abstractmethod
    def verify(self) -> VerificationResult:
        """Run verification and return observed evidence."""
