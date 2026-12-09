"""Input validation helpers and domain exceptions for SmartCampus."""

from datetime import datetime
import re

VALID_ATTENDANCE_STATUSES = ("PRESENT", "ABSENT", "LATE")
_STUDENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{2,32}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class CampusError(Exception):
    """Base exception for SmartCampus domain and validation errors."""


class ValidationError(CampusError):
    """Raised when user-provided input fails validation rules."""


class DuplicateStudentError(CampusError):
    """Raised when attempting to register an already-existing student ID."""


class StudentNotFoundError(CampusError):
    """Raised when a requested student ID does not exist."""


def validate_non_empty(value: str, field_name: str) -> str:
    """Ensure a string value is not blank after stripping whitespace."""
    if not isinstance(value, str):
        raise ValidationError(f"{field_name} must be text.")
    cleaned = value.strip()
    if not cleaned:
        raise ValidationError(f"{field_name} cannot be empty.")
    return cleaned


def validate_student_id(student_id: str) -> str:
    """Validate and normalize a student ID (2-32 alphanumeric, '-' or '_' chars)."""
    cleaned = validate_non_empty(student_id, "Student ID")
    if not _STUDENT_ID_RE.match(cleaned):
        raise ValidationError(
            "Student ID must be 2-32 characters using only letters, digits, '-' or '_'."
        )
    return cleaned


def validate_email(email: str) -> str:
    """Validate basic email address format."""
    cleaned = validate_non_empty(email, "Email")
    if not _EMAIL_RE.match(cleaned):
        raise ValidationError("Please enter a valid email address (e.g., name@campus.edu).")
    return cleaned


def validate_semester(semester: str) -> str:
    """Validate semester input (positive semester number 1-12 or non-empty term name)."""
    cleaned = validate_non_empty(semester, "Semester")
    try:
        numeric = int(cleaned)
    except ValueError:
        return cleaned
    if numeric < 1 or numeric > 12:
        raise ValidationError("Numeric semester must be between 1 and 12.")
    return str(numeric)


def validate_date(date_str: str) -> str:
    """Validate a calendar date in YYYY-MM-DD format."""
    cleaned = validate_non_empty(date_str, "Date")
    try:
        datetime.strptime(cleaned, "%Y-%m-%d")
    except ValueError as exc:
        raise ValidationError("Date must follow YYYY-MM-DD format (e.g., 2026-12-09).") from exc
    return cleaned


def validate_attendance_status(status: str) -> str:
    """Validate and normalize attendance status to PRESENT, ABSENT, or LATE."""
    cleaned = validate_non_empty(status, "Attendance status").upper()
    if cleaned not in VALID_ATTENDANCE_STATUSES:
        allowed = ", ".join(VALID_ATTENDANCE_STATUSES)
        raise ValidationError(f"Attendance status must be one of: {allowed}.")
    return cleaned
