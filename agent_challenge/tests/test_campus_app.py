"""Automated pytest suite for SmartCampus features, validation, CLI, and persistence."""

import json

import pytest

from campus_app.cli import CampusCLI
from campus_app.manager import CampusManager
from campus_app.storage import Database
from campus_app.validators import (
    DuplicateStudentError,
    StudentNotFoundError,
    ValidationError,
)


def test_register_view_and_search_students(manager: CampusManager) -> None:
    """Students can be registered, listed, and searched by ID."""
    created = manager.register_student(
        student_id="S101",
        name="Aarav Sharma",
        email="aarav@campus.edu",
        course="Computer Science",
        semester="3",
    )
    assert created.student_id == "S101"

    all_students = manager.get_all_students()
    assert len(all_students) == 1
    assert all_students[0].name == "Aarav Sharma"

    found = manager.search_student_by_id("s101")
    assert found is not None
    assert found.email == "aarav@campus.edu"

    assert manager.search_student_by_id("S999") is None


def test_duplicate_student_id_rejected(manager: CampusManager) -> None:
    """Registering a duplicate student ID (including case differences) raises DuplicateStudentError."""
    manager.register_student("S101", "Alice", "alice@campus.edu", "CS", "1")

    with pytest.raises(DuplicateStudentError):
        manager.register_student("S101", "Bob", "bob@campus.edu", "CS", "1")

    with pytest.raises(DuplicateStudentError):
        manager.register_student("s101", "Bob", "bob@campus.edu", "CS", "1")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"student_id": "", "name": "A", "email": "a@b.com", "course": "CS", "semester": "1"},
        {"student_id": "BAD ID!", "name": "A", "email": "a@b.com", "course": "CS", "semester": "1"},
        {"student_id": "S102", "name": "   ", "email": "a@b.com", "course": "CS", "semester": "1"},
        {"student_id": "S102", "name": "A", "email": "invalid-email", "course": "CS", "semester": "1"},
        {"student_id": "S102", "name": "A", "email": "a@b.com", "course": "", "semester": "1"},
        {"student_id": "S102", "name": "A", "email": "a@b.com", "course": "CS", "semester": "0"},
        {"student_id": "S102", "name": "A", "email": "a@b.com", "course": "CS", "semester": "15"},
    ],
)
def test_register_student_rejects_invalid_inputs(manager: CampusManager, kwargs: dict) -> None:
    """Invalid registration arguments raise ValidationError."""
    with pytest.raises(ValidationError):
        manager.register_student(**kwargs)


def test_record_attendance_and_generate_reports(manager: CampusManager) -> None:
    """Attendance recording validates inputs, updates existing entries, and builds reports."""
    manager.register_student("S201", "Maya Verma", "maya@campus.edu", "Database Systems", "4")
    manager.register_student("S202", "Rohan Das", "rohan@campus.edu", "Database Systems", "4")

    rec1 = manager.record_attendance("S201", "2026-12-01", "present", "Database Systems")
    assert rec1.status == "PRESENT"

    # Same student + date + course updates existing record rather than duplicating
    updated = manager.record_attendance("S201", "2026-12-01", "late", "Database Systems")
    assert updated.status == "LATE"

    manager.record_attendance("S201", "2026-12-02", "absent", "Database Systems")
    manager.record_attendance("S202", "2026-12-01", "present", "Database Systems")

    overall = manager.get_attendance_report()
    assert overall["total_records"] == 3
    assert overall["present_count"] == 1
    assert overall["late_count"] == 1
    assert overall["absent_count"] == 1
    assert overall["attendance_percentage"] == 66.67

    maya_report = manager.get_attendance_report(student_id="S201")
    assert maya_report["total_records"] == 2
    assert maya_report["late_count"] == 1
    assert maya_report["absent_count"] == 1
    assert maya_report["attendance_percentage"] == 50.0


def test_attendance_rejects_unknown_student_and_invalid_fields(manager: CampusManager) -> None:
    """Attendance rejects unknown student IDs, invalid dates, and invalid status values."""
    manager.register_student("S301", "Neha", "neha@campus.edu", "Algorithms", "5")

    with pytest.raises(StudentNotFoundError):
        manager.record_attendance("NOPE", "2026-12-01", "PRESENT", "Algorithms")

    with pytest.raises(ValidationError):
        manager.record_attendance("S301", "2026-02-30", "PRESENT", "Algorithms")

    with pytest.raises(ValidationError):
        manager.record_attendance("S301", "2026-12-01", "EXCUSED", "Algorithms")


def test_timetable_viewing_and_filtering(manager: CampusManager) -> None:
    """Default timetable is loaded and supports filtering by day and course."""
    full_week = manager.get_timetable()
    assert len(full_week) >= 8

    monday = manager.get_timetable(day="monday")
    assert len(monday) == 2
    assert all(item["day"] == "Monday" for item in monday)

    db_slots = manager.get_timetable(course="Database")
    assert len(db_slots) == 2


def test_json_persistence_across_application_restart(tmp_path) -> None:
    """Data written to JSON files persists across fresh Database and CampusManager instances."""
    students_file = tmp_path / "students.json"
    attendance_file = tmp_path / "attendance.json"
    timetable_file = tmp_path / "timetable.json"

    # First session
    db1 = Database(str(students_file), str(attendance_file), str(timetable_file))
    mgr1 = CampusManager(database=db1)
    mgr1.register_student("S401", "Kabir Nair", "kabir@campus.edu", "CS101", "2")
    mgr1.record_attendance("S401", "2026-12-05", "PRESENT", "CS101")

    # Verify JSON files actually written to disk
    assert json.loads(students_file.read_text(encoding="utf-8"))[0]["student_id"] == "S401"
    assert json.loads(attendance_file.read_text(encoding="utf-8"))[0]["status"] == "PRESENT"

    # Simulated application restart with brand-new Database and CampusManager
    db2 = Database(str(students_file), str(attendance_file), str(timetable_file))
    mgr2 = CampusManager(database=db2)

    loaded_students = mgr2.get_all_students()
    assert len(loaded_students) == 1
    assert loaded_students[0].name == "Kabir Nair"

    report = mgr2.get_attendance_report(student_id="S401")
    assert report["total_records"] == 1
    assert report["present_count"] == 1
    assert report["attendance_percentage"] == 100.0


def test_cli_menu_end_to_end_and_error_recovery(tmp_path) -> None:
    """Interactive CLI supports all menu workflows and recovers from invalid inputs."""
    db = Database(
        str(tmp_path / "students.json"),
        str(tmp_path / "attendance.json"),
        str(tmp_path / "timetable.json"),
    )
    mgr = CampusManager(database=db)

    scripted_inputs = iter(
        [
            "99",  # invalid menu option
            "1", "S501", "Priya Sen", "priya@campus.edu", "Data Structures", "3",  # register
            "1", "S501", "Duplicate", "dup@campus.edu", "CS", "3",  # duplicate ID error
            "2",  # view all students
            "3", "S501",  # search student
            "4", "S501", "2026-12-08", "PRESENT", "Data Structures",  # record attendance
            "5", "S501", "",  # attendance report
            "6", "Monday",  # timetable
            "0",  # exit
        ]
    )
    outputs: list[str] = []

    cli = CampusCLI(
        manager=mgr,
        input_fn=lambda _prompt: next(scripted_inputs),
        output_fn=outputs.append,
    )
    cli.run()

    joined = "\n".join(outputs)
    assert "Invalid option" in joined
    assert "Student registered: S501 - Priya Sen" in joined
    assert "already registered" in joined
    assert "[S501] Priya Sen" in joined
    assert "Attendance saved: S501 on 2026-12-08" in joined
    assert "Attendance Rate: 100.0%" in joined
    assert "Monday | 09:00 AM - 10:30 AM" in joined
    assert "Goodbye!" in joined
