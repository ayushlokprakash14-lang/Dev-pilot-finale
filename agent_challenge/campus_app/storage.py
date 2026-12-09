"""
Campus Management System (SmartCampus) - Data models and storage backend.
Handles persistence of students and attendance records in JSON files.
"""

import json
import os
from typing import Dict, List, Optional, Any

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
STUDENTS_FILE = os.path.join(DATA_DIR, "students.json")
ATTENDANCE_FILE = os.path.join(DATA_DIR, "attendance.json")
TIMETABLE_FILE = os.path.join(DATA_DIR, "timetable.json")

def ensure_data_dir() -> None:
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR, exist_ok=True)

class Student:
    def __init__(self, student_id: str, name: str, email: str, course: str, semester: str):
        self.student_id = student_id.strip()
        self.name = name.strip()
        self.email = email.strip()
        self.course = course.strip()
        self.semester = semester.strip()

    def to_dict(self) -> Dict[str, str]:
        return {
            "student_id": self.student_id,
            "name": self.name,
            "email": self.email,
            "course": self.course,
            "semester": self.semester
        }

    @classmethod
    def from_dict(cls, data: Dict[str, str]) -> 'Student':
        return cls(
            student_id=data.get("student_id", ""),
            name=data.get("name", ""),
            email=data.get("email", ""),
            course=data.get("course", ""),
            semester=data.get("semester", "")
        )

class AttendanceRecord:
    def __init__(self, student_id: str, date: str, status: str, course: str):
        self.student_id = student_id.strip()
        self.date = date.strip() # YYYY-MM-DD
        self.status = status.strip().upper() # Present, Absent, Late
        self.course = course.strip()

    def to_dict(self) -> Dict[str, str]:
        return {
            "student_id": self.student_id,
            "date": self.date,
            "status": self.status,
            "course": self.course
        }

    @classmethod
    def from_dict(cls, data: Dict[str, str]) -> 'AttendanceRecord':
        return cls(
            student_id=data.get("student_id", ""),
            date=data.get("date", ""),
            status=data.get("status", ""),
            course=data.get("course", "")
        )

class Database:
    def __init__(self, students_path: str = STUDENTS_FILE, attendance_path: str = ATTENDANCE_FILE, timetable_path: str = TIMETABLE_FILE):
        self.students_path = students_path
        self.attendance_path = attendance_path
        self.timetable_path = timetable_path
        ensure_data_dir()
        self._init_default_timetable()

    def _init_default_timetable(self) -> None:
        if not os.path.exists(self.timetable_path):
            default_timetable = [
                {"day": "Monday", "time": "09:00 AM - 10:30 AM", "course": "Computer Science 101", "room": "Hall A", "instructor": "Dr. Smith"},
                {"day": "Monday", "time": "11:00 AM - 12:30 PM", "course": "Data Structures", "room": "Lab 2", "instructor": "Prof. Johnson"},
                {"day": "Tuesday", "time": "09:00 AM - 10:30 AM", "course": "Database Systems", "room": "Hall B", "instructor": "Dr. Lee"},
                {"day": "Tuesday", "time": "02:00 PM - 03:30 PM", "course": "Software Engineering", "room": "Hall A", "instructor": "Prof. Davis"},
                {"day": "Wednesday", "time": "09:00 AM - 10:30 AM", "course": "Computer Science 101", "room": "Hall A", "instructor": "Dr. Smith"},
                {"day": "Wednesday", "time": "11:00 AM - 12:30 PM", "course": "Algorithms", "room": "Lab 1", "instructor": "Dr. White"},
                {"day": "Thursday", "time": "10:00 AM - 11:30 AM", "course": "Database Systems", "room": "Hall B", "instructor": "Dr. Lee"},
                {"day": "Friday", "time": "09:00 AM - 11:00 AM", "course": "Software Engineering Project", "room": "Lab 3", "instructor": "Prof. Davis"}
            ]
            with open(self.timetable_path, 'w', encoding='utf-8') as f:
                json.dump(default_timetable, f, indent=2)

    def load_students(self) -> List[Student]:
        if not os.path.exists(self.students_path):
            return []
        try:
            with open(self.students_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return [Student.from_dict(item) for item in data]
        except (json.JSONDecodeError, IOError):
            return []

    def save_students(self, students: List[Student]) -> None:
        ensure_data_dir()
        data = [s.to_dict() for s in students]
        with open(self.students_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)

    def save_student(self, student: Student) -> None:
        students = self.load_students()
        for idx, existing in enumerate(students):
            if existing.student_id.lower() == student.student_id.lower():
                students[idx] = student
                self.save_students(students)
                return
        students.append(student)
        self.save_students(students)

    def update_student(self, original_student_id: str, student: Student) -> None:
        students = self.load_students()
        for idx, existing in enumerate(students):
            if existing.student_id.lower() == original_student_id.strip().lower():
                students[idx] = student
                self.save_students(students)
                return
        raise ValueError(f"Student ID '{original_student_id}' not found.")

    def delete_student(self, student_id: str) -> bool:
        students = self.load_students()
        filtered = [s for s in students if s.student_id.lower() != student_id.strip().lower()]
        if len(filtered) == len(students):
            return False
        self.save_students(filtered)
        records = [r for r in self.load_attendance() if r.student_id.lower() != student_id.strip().lower()]
        self.save_attendance(records)
        return True

    def load_attendance(self) -> List[AttendanceRecord]:
        if not os.path.exists(self.attendance_path):
            return []
        try:
            with open(self.attendance_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return [AttendanceRecord.from_dict(item) for item in data]
        except (json.JSONDecodeError, IOError):
            return []

    def save_attendance(self, records_or_record: Any) -> Any:
        ensure_data_dir()
        if isinstance(records_or_record, list):
            data = [r.to_dict() for r in records_or_record]
            with open(self.attendance_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)
            return None

        record: AttendanceRecord = records_or_record
        records = self.load_attendance()
        for existing in records:
            if (
                existing.student_id.lower() == record.student_id.lower()
                and existing.date == record.date
                and existing.course.lower() == record.course.lower()
            ):
                existing.status = record.status
                existing.course = record.course
                self.save_attendance(records)
                return existing
        records.append(record)
        self.save_attendance(records)
        return record

    def load_timetable(self) -> List[Dict[str, str]]:
        if not os.path.exists(self.timetable_path):
            self._init_default_timetable()
        try:
            with open(self.timetable_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return []
