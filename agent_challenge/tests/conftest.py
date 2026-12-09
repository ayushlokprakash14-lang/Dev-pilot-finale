"""Pytest fixtures and import path configuration for SmartCampus tests."""

import os
import sys

import pytest

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from campus_app.manager import CampusManager  # noqa: E402
from campus_app.storage import Database  # noqa: E402


@pytest.fixture()
def temp_db(tmp_path) -> Database:
    """Create an isolated JSON Database inside pytest's temporary directory."""
    return Database(
        students_path=str(tmp_path / "students.json"),
        attendance_path=str(tmp_path / "attendance.json"),
        timetable_path=str(tmp_path / "timetable.json"),
    )


@pytest.fixture()
def manager(temp_db: Database) -> CampusManager:
    """Create a CampusManager backed by an isolated temporary Database."""
    return CampusManager(database=temp_db)
