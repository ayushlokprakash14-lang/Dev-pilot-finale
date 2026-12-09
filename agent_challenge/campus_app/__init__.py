"""SmartCampus (Campus Management System) Python package."""

from campus_app.manager import CampusManager
from campus_app.storage import AttendanceRecord, Database, Student
from campus_app.validators import (
    CampusError,
    DuplicateStudentError,
    StudentNotFoundError,
    ValidationError,
)

__all__ = [
    "AttendanceRecord",
    "CampusError",
    "CampusManager",
    "Database",
    "DuplicateStudentError",
    "Student",
    "StudentNotFoundError",
    "ValidationError",
]
