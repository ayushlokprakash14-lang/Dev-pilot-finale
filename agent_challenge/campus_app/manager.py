"""
Core Campus Management System business logic for SmartCampus Desktop Management System,
backed by SQLiteDatabase and robust validators.
"""

from typing import Any, Dict, List, Optional

from campus_app.sqlite_storage import SQLiteDatabase, Student, AttendanceRecord
from campus_app.validators import (
    DuplicateStudentError,
    StudentNotFoundError,
    validate_attendance_status,
    validate_date,
    validate_email,
    validate_non_empty,
    validate_semester,
    validate_student_id,
)


class CampusManager:
    """Coordinates student, attendance, and timetable operations over SQLite storage."""

    def __init__(self, database: Optional[SQLiteDatabase] = None) -> None:
        self.db = database or SQLiteDatabase()

    def register_student(
        self,
        student_id: str,
        name: str,
        email: str,
        course: str,
        semester: str,
    ) -> Student:
        """Validate inputs, reject duplicate IDs, and persist a new student."""
        clean_id = validate_student_id(student_id)
        clean_name = validate_non_empty(name, "Name")
        clean_email = validate_email(email)
        clean_course = validate_non_empty(course, "Course")
        clean_semester = validate_semester(semester)

        # Check existing student IDs (case-insensitive check)
        existing_students = self.db.load_students()
        if any(s.student_id.lower() == clean_id.lower() for s in existing_students):
            raise DuplicateStudentError(f"Student ID '{clean_id}' is already registered.")

        student = Student(
            student_id=clean_id,
            name=clean_name,
            email=clean_email,
            course=clean_course,
            semester=clean_semester,
        )
        self.db.save_student(student)
        return student

    def update_student(
        self,
        original_student_id: str,
        student_id: str,
        name: str,
        email: str,
        course: str,
        semester: str,
    ) -> Student:
        """Validate inputs, check duplicates, and update an existing student."""
        clean_id = validate_student_id(student_id)
        clean_name = validate_non_empty(name, "Name")
        clean_email = validate_email(email)
        clean_course = validate_non_empty(course, "Course")
        clean_semester = validate_semester(semester)

        student = Student(
            student_id=clean_id,
            name=clean_name,
            email=clean_email,
            course=clean_course,
            semester=clean_semester,
        )
        self.db.update_student(original_student_id, student)
        return student

    def delete_student(self, student_id: str) -> bool:
        """Delete student and cascading attendance records by ID."""
        clean_id = validate_student_id(student_id)
        found = self.db.delete_student(clean_id)
        if not found:
            raise StudentNotFoundError(f"No student found with ID '{clean_id}'.")
        return True

    def get_all_students(self) -> List[Student]:
        """Return all registered students."""
        return self.db.load_students()

    def search_student_by_id(self, student_id: str) -> Optional[Student]:
        """Find a student by ID (case-insensitive), or return None if not found."""
        if not student_id or not student_id.strip():
            return None
        clean_id = student_id.strip()
        for student in self.db.load_students():
            if student.student_id.lower() == clean_id.lower():
                return student
        return None

    def get_student_by_id(self, student_id: str) -> Student:
        """Return the matching student or raise StudentNotFoundError."""
        student = self.search_student_by_id(student_id)
        if student is None:
            raise StudentNotFoundError(f"No student found with ID '{student_id.strip()}'.")
        return student

    def record_attendance(
        self,
        student_id: str,
        date: str,
        status: str,
        course: str,
    ) -> AttendanceRecord:
        """Record or update attendance for a registered student and persist to SQLite."""
        student = self.get_student_by_id(student_id)
        clean_date = validate_date(date)
        clean_status = validate_attendance_status(status)
        clean_course = validate_non_empty(course, "Course")

        record = AttendanceRecord(
            student_id=student.student_id,
            date=clean_date,
            status=clean_status,
            course=clean_course,
        )
        return self.db.save_attendance(record)

    @staticmethod
    def _summarize_records(records: List[AttendanceRecord]) -> Dict[str, Any]:
        total = len(records)
        present = sum(1 for r in records if r.status == "PRESENT")
        absent = sum(1 for r in records if r.status == "ABSENT")
        late = sum(1 for r in records if r.status == "LATE")
        attended = present + late
        percentage = round((attended / total) * 100.0, 2) if total > 0 else 0.0
        return {
            "total_records": total,
            "present_count": present,
            "absent_count": absent,
            "late_count": late,
            "attendance_percentage": percentage,
        }

    def get_attendance_report(
        self,
        student_id: Optional[str] = None,
        course: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate an attendance summary and matching records, optionally filtered."""
        records = self.db.load_attendance()
        students = self.db.load_students()
        student_names = {s.student_id.lower(): s.name for s in students}

        target_student: Optional[Student] = None
        if student_id is not None and student_id.strip():
            target_student = self.get_student_by_id(student_id)
            records = [
                r
                for r in records
                if r.student_id.lower() == target_student.student_id.lower()
            ]

        if course is not None and course.strip():
            course_filter = course.strip().lower()
            records = [r for r in records if r.course.lower() == course_filter]

        summary = self._summarize_records(records)

        per_student: Dict[str, Dict[str, Any]] = {}
        for record in records:
            key = record.student_id.lower()
            bucket = per_student.setdefault(
                key,
                {
                    "student_id": record.student_id,
                    "student_name": student_names.get(key, "Unknown"),
                    "records": [],
                },
            )
            bucket["records"].append(record)

        student_summaries: List[Dict[str, Any]] = []
        for bucket in per_student.values():
            stats = self._summarize_records(bucket["records"])
            student_summaries.append(
                {
                    "student_id": bucket["student_id"],
                    "student_name": bucket["student_name"],
                    **stats,
                }
            )

        return {
            **summary,
            "student": target_student.to_dict() if target_student else None,
            "student_summaries": student_summaries,
            "records": [r.to_dict() for r in records],
        }

    def get_timetable(
        self,
        day: Optional[str] = None,
        course: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """Return timetable entries, optionally filtered by day or course."""
        entries = self.db.load_timetable()
        if day is not None and day.strip():
            day_filter = day.strip().lower()
            entries = [e for e in entries if e.get("day", "").lower() == day_filter]
        if course is not None and course.strip():
            course_filter = course.strip().lower()
            entries = [
                e for e in entries if course_filter in e.get("course", "").lower()
            ]
        return entries
