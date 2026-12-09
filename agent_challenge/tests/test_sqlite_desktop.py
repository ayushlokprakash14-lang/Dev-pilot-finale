"""Automated pytest suite for SmartCampus SQLite database layer and desktop management logic."""

import os
import pytest

from campus_app.sqlite_storage import SQLiteDatabase, Student, AttendanceRecord
from campus_app.manager import CampusManager
from campus_app.validators import (
    DuplicateStudentError,
    StudentNotFoundError,
    ValidationError,
)


@pytest.fixture()
def sqlite_db(tmp_path):
    db_file = str(tmp_path / "test_smartcampus.db")
    db = SQLiteDatabase(db_path=db_file)
    return db


@pytest.fixture()
def sqlite_manager(sqlite_db):
    return CampusManager(database=sqlite_db)


def test_sqlite_student_crud(sqlite_manager):
    """Test student registration, loading, search, update, and deletion with SQLite backend."""
    # Register student
    s = sqlite_manager.register_student("S101", "Aarav Sharma", "aarav@campus.edu", "Computer Science", "3")
    assert s.student_id == "S101"

    # Load all students
    all_students = sqlite_manager.get_all_students()
    assert len(all_students) == 1
    assert all_students[0].name == "Aarav Sharma"

    # Search student by ID
    found = sqlite_manager.search_student_by_id("s101")
    assert found is not None
    assert found.email == "aarav@campus.edu"

    # Update student
    updated = sqlite_manager.update_student("S101", "S101", "Aarav Kumar Sharma", "aarav.kumar@campus.edu", "Computer Science", "4")
    assert updated.name == "Aarav Kumar Sharma"
    assert updated.semester == "4"

    # Delete student
    deleted = sqlite_manager.delete_student("S101")
    assert deleted is True
    assert len(sqlite_manager.get_all_students()) == 0


def test_sqlite_duplicate_student_id_rejection(sqlite_manager):
    """Duplicate student IDs are rejected by SQLite manager."""
    sqlite_manager.register_student("S102", "Priya Sen", "priya@campus.edu", "Data Science", "2")
    with pytest.raises(DuplicateStudentError):
        sqlite_manager.register_student("S102", "Duplicate", "dup@campus.edu", "CS", "1")
    with pytest.raises(DuplicateStudentError):
        sqlite_manager.register_student("s102", "Duplicate", "dup@campus.edu", "CS", "1")


def test_sqlite_attendance_recording_and_percentage(sqlite_manager):
    """Test attendance recording, duplicate prevention, and percentage calculation."""
    sqlite_manager.register_student("S201", "Maya Verma", "maya@campus.edu", "Database Systems", "4")
    sqlite_manager.register_student("S202", "Rohan Das", "rohan@campus.edu", "Database Systems", "4")

    # Record attendance
    r1 = sqlite_manager.record_attendance("S201", "2026-12-01", "PRESENT", "Database Systems")
    assert r1.status == "PRESENT"

    # Duplicate entry on same date and course updates status (UPSERT)
    r1_update = sqlite_manager.record_attendance("S201", "2026-12-01", "LATE", "Database Systems")
    assert r1_update.status == "LATE"

    sqlite_manager.record_attendance("S201", "2026-12-02", "ABSENT", "Database Systems")
    sqlite_manager.record_attendance("S202", "2026-12-01", "PRESENT", "Database Systems")

    report = sqlite_manager.get_attendance_report()
    assert report["total_records"] == 3
    assert report["present_count"] == 1
    assert report["late_count"] == 1
    assert report["absent_count"] == 1
    assert report["attendance_percentage"] == 66.67


def test_sqlite_timetable_retrieval(sqlite_manager):
    """Test default timetable loading and filtering."""
    full_timetable = sqlite_manager.get_timetable()
    assert len(full_timetable) >= 8

    monday_slots = sqlite_manager.get_timetable(day="Monday")
    assert len(monday_slots) == 2
    assert all(slot["day"] == "Monday" for slot in monday_slots)

    db_slots = sqlite_manager.get_timetable(course="Database Systems")
    assert len(db_slots) == 2


def test_sqlite_persistence_across_reopen(tmp_path):
    """Data persists across database connection restarts."""
    db_file = str(tmp_path / "persistent_campus.db")

    # Session 1
    db1 = SQLiteDatabase(db_path=db_file)
    mgr1 = CampusManager(database=db1)
    mgr1.register_student("S301", "Kabir Nair", "kabir@campus.edu", "Algorithms", "5")
    mgr1.record_attendance("S301", "2026-12-10", "PRESENT", "Algorithms")

    # Session 2 (reopened connection)
    db2 = SQLiteDatabase(db_path=db_file)
    mgr2 = CampusManager(database=db2)

    students = mgr2.get_all_students()
    assert len(students) == 1
    assert students[0].name == "Kabir Nair"

    report = mgr2.get_attendance_report(student_id="S301")
    assert report["total_records"] == 1
    assert report["present_count"] == 1
    assert report["attendance_percentage"] == 100.0
