"""
SQLite Storage Backend and Database Layer for SmartCampus Desktop Management System.
Handles persistent relational database storage with automatic schema initialization,
parameterized queries, and robust error handling.
"""

import os
import sqlite3
from typing import Any, Dict, List, Optional

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
DB_FILE = os.path.join(DATA_DIR, "smartcampus.db")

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
    def __init__(self, student_id: str, date: str, status: str, course: str, record_id: Optional[int] = None):
        self.student_id = student_id.strip()
        self.date = date.strip() # YYYY-MM-DD
        self.status = status.strip().upper() # PRESENT, ABSENT, LATE
        self.course = course.strip()
        self.record_id = record_id

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id,
            "student_id": self.student_id,
            "date": self.date,
            "status": self.status,
            "course": self.course
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AttendanceRecord':
        return cls(
            student_id=str(data.get("student_id", "")),
            date=str(data.get("date", "")),
            status=str(data.get("status", "")),
            course=str(data.get("course", "")),
            record_id=data.get("record_id")
        )

class SQLiteDatabase:
    """SQLite database backend for SmartCampus Desktop Management System."""

    def __init__(self, db_path: str = DB_FILE):
        self.db_path = db_path
        ensure_data_dir()
        self._init_schema()
        self._init_default_timetable()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        """Create relational tables with primary keys, foreign keys, and indexes."""
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS students (
                        student_id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        email TEXT NOT NULL,
                        course TEXT NOT NULL,
                        semester TEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS attendance (
                        record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        student_id TEXT NOT NULL,
                        date TEXT NOT NULL,
                        status TEXT NOT NULL,
                        course TEXT NOT NULL,
                        FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE,
                        UNIQUE(student_id, date, course)
                    );
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS timetable (
                        timetable_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        day TEXT NOT NULL,
                        time TEXT NOT NULL,
                        course TEXT NOT NULL,
                        room TEXT NOT NULL,
                        instructor TEXT NOT NULL
                    );
                """)
                conn.commit()
        except sqlite3.Error as e:
            raise RuntimeError(f"Database schema initialization failed: {e}") from e

    def _init_default_timetable(self) -> None:
        """Populate default timetable if table is empty."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM timetable;")
                count = cursor.fetchone()[0]
                if count == 0:
                    default_timetable = [
                        ("Monday", "09:00 AM - 10:30 AM", "Computer Science 101", "Hall A", "Dr. Smith"),
                        ("Monday", "11:00 AM - 12:30 PM", "Data Structures", "Lab 2", "Prof. Johnson"),
                        ("Tuesday", "09:00 AM - 10:30 AM", "Database Systems", "Hall B", "Dr. Lee"),
                        ("Tuesday", "02:00 PM - 03:30 PM", "Software Engineering", "Hall A", "Prof. Davis"),
                        ("Wednesday", "09:00 AM - 10:30 AM", "Computer Science 101", "Hall A", "Dr. Smith"),
                        ("Wednesday", "11:00 AM - 12:30 PM", "Algorithms", "Lab 1", "Dr. White"),
                        ("Thursday", "10:00 AM - 11:30 AM", "Database Systems", "Hall B", "Dr. Lee"),
                        ("Friday", "09:00 AM - 11:00 AM", "Software Engineering Project", "Lab 3", "Prof. Davis")
                    ]
                    cursor.executemany(
                        """
                        INSERT INTO timetable (day, time, course, room, instructor)
                        VALUES (?, ?, ?, ?, ?);
                        """,
                        default_timetable
                    )
                    conn.commit()
        except sqlite3.Error as e:
            raise RuntimeError(f"Default timetable initialization failed: {e}") from e

    def load_students(self) -> List[Student]:
        """Load all students ordered by student_id using parameterized/safe query."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT student_id, name, email, course, semester FROM students ORDER BY student_id;")
                rows = cursor.fetchall()
                return [
                    Student(
                        student_id=row["student_id"],
                        name=row["name"],
                        email=row["email"],
                        course=row["course"],
                        semester=row["semester"]
                    )
                    for row in rows
                ]
        except sqlite3.Error as e:
            raise RuntimeError(f"Failed to load students from database: {e}") from e

    def save_student(self, student: Student) -> None:
        """Insert or replace a student record securely."""
        try:
            with self._get_connection() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO students (student_id, name, email, course, semester)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (student.student_id, student.name, student.email, student.course, student.semester)
                )
                conn.commit()
        except sqlite3.Error as e:
            raise RuntimeError(f"Failed to save student record: {e}") from e

    def update_student(self, original_student_id: str, student: Student) -> None:
        """Update an existing student record, handling primary key change if needed."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                if original_student_id.strip().lower() != student.student_id.strip().lower():
                    # Check if new ID already exists
                    cursor.execute("SELECT 1 FROM students WHERE student_id = ?;", (student.student_id,))
                    if cursor.fetchone():
                        raise sqlite3.IntegrityError(f"Student ID '{student.student_id}' already exists.")
                
                conn.execute(
                    """
                    UPDATE students 
                    SET student_id = ?, name = ?, email = ?, course = ?, semester = ?
                    WHERE student_id = ?;
                    """,
                    (student.student_id, student.name, student.email, student.course, student.semester, original_student_id)
                )
                conn.commit()
        except sqlite3.IntegrityError:
            raise
        except sqlite3.Error as e:
            raise RuntimeError(f"Failed to update student record: {e}") from e

    def delete_student(self, student_id: str) -> bool:
        """Delete student and cascading attendance records."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM students WHERE student_id = ?;", (student_id,))
                conn.commit()
                return cursor.rowcount > 0
        except sqlite3.Error as e:
            raise RuntimeError(f"Failed to delete student: {e}") from e

    def load_attendance(self) -> List[AttendanceRecord]:
        """Load all attendance records."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT record_id, student_id, date, status, course FROM attendance ORDER BY date DESC, student_id ASC;")
                rows = cursor.fetchall()
                return [
                    AttendanceRecord(
                        record_id=row["record_id"],
                        student_id=row["student_id"],
                        date=row["date"],
                        status=row["status"],
                        course=row["course"]
                    )
                    for row in rows
                ]
        except sqlite3.Error as e:
            raise RuntimeError(f"Failed to load attendance records: {e}") from e

    def save_attendance(self, record: AttendanceRecord) -> AttendanceRecord:
        """Insert or update an attendance record ensuring unique student_id, date, course."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    INSERT INTO attendance (student_id, date, status, course)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(student_id, date, course) 
                    DO UPDATE SET status = excluded.status;
                    """,
                    (record.student_id, record.date, record.status, record.course)
                )
                conn.commit()
                if not record.record_id:
                    cursor.execute(
                        "SELECT record_id FROM attendance WHERE student_id = ? AND date = ? AND course = ?;",
                        (record.student_id, record.date, record.course)
                    )
                    row = cursor.fetchone()
                    if row:
                        record.record_id = row["record_id"]
                return record
        except sqlite3.Error as e:
            raise RuntimeError(f"Failed to save attendance record: {e}") from e

    def load_timetable(self) -> List[Dict[str, str]]:
        """Load timetable entries."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT day, time, course, room, instructor FROM timetable;")
                rows = cursor.fetchall()
                return [
                    {
                        "day": row["day"],
                        "time": row["time"],
                        "course": row["course"],
                        "room": row["room"],
                        "instructor": row["instructor"]
                    }
                    for row in rows
                ]
        except sqlite3.Error as e:
            raise RuntimeError(f"Failed to load timetable: {e}") from e
