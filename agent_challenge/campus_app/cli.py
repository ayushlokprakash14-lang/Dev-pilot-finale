"""Menu-driven command-line interface for SmartCampus."""

from typing import Callable, Optional

from campus_app.manager import CampusManager
from campus_app.validators import CampusError


class CampusCLI:
    """Interactive menu-driven CLI for SmartCampus operations."""

    def __init__(
        self,
        manager: Optional[CampusManager] = None,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
    ) -> None:
        self.manager = manager or CampusManager()
        self.input_fn = input_fn
        self.output_fn = output_fn

    def _print_menu(self) -> None:
        self.output_fn("\n=== SmartCampus Management System ===")
        self.output_fn("1. Register Student")
        self.output_fn("2. View All Students")
        self.output_fn("3. Search Student by ID")
        self.output_fn("4. Record Attendance")
        self.output_fn("5. View Attendance Report")
        self.output_fn("6. View Timetable")
        self.output_fn("0. Exit")

    def _prompt(self, label: str) -> str:
        return self.input_fn(label)

    def handle_register_student(self) -> None:
        self.output_fn("\n--- Register Student ---")
        student_id = self._prompt("Student ID (e.g., S101): ")
        name = self._prompt("Full Name: ")
        email = self._prompt("Email: ")
        course = self._prompt("Course: ")
        semester = self._prompt("Semester: ")

        student = self.manager.register_student(
            student_id=student_id,
            name=name,
            email=email,
            course=course,
            semester=semester,
        )
        self.output_fn(
            f"Student registered: {student.student_id} - {student.name} ({student.course}, Sem {student.semester})"
        )

    def handle_view_all_students(self) -> None:
        self.output_fn("\n--- Registered Students ---")
        students = self.manager.get_all_students()
        if not students:
            self.output_fn("No students registered yet.")
            return
        for idx, s in enumerate(students, start=1):
            self.output_fn(
                f"{idx}. [{s.student_id}] {s.name} | {s.email} | {s.course} | Semester {s.semester}"
            )

    def handle_search_student(self) -> None:
        self.output_fn("\n--- Search Student ---")
        student_id = self._prompt("Enter Student ID: ")
        student = self.manager.search_student_by_id(student_id)
        if student is None:
            self.output_fn(f"No student found with ID '{student_id.strip()}'.")
            return
        self.output_fn(
            f"Found: [{student.student_id}] {student.name} | {student.email} | "
            f"{student.course} | Semester {student.semester}"
        )

    def handle_record_attendance(self) -> None:
        self.output_fn("\n--- Record Attendance ---")
        student_id = self._prompt("Student ID: ")
        date = self._prompt("Date (YYYY-MM-DD): ")
        status = self._prompt("Status (PRESENT / ABSENT / LATE): ")
        course = self._prompt("Course: ")

        record = self.manager.record_attendance(
            student_id=student_id,
            date=date,
            status=status,
            course=course,
        )
        self.output_fn(
            f"Attendance saved: {record.student_id} on {record.date} for {record.course} -> {record.status}"
        )

    def handle_attendance_report(self) -> None:
        self.output_fn("\n--- Attendance Report ---")
        student_id = self._prompt("Student ID (leave blank for all students): ")
        course = self._prompt("Course filter (leave blank for all courses): ")

        report = self.manager.get_attendance_report(
            student_id=student_id or None,
            course=course or None,
        )
        self.output_fn(
            f"Total Records: {report['total_records']} | "
            f"Present: {report['present_count']} | "
            f"Late: {report['late_count']} | "
            f"Absent: {report['absent_count']} | "
            f"Attendance Rate: {report['attendance_percentage']}%"
        )
        if report["student_summaries"]:
            self.output_fn("Per-Student Breakdown:")
            for item in report["student_summaries"]:
                self.output_fn(
                    f"  - {item['student_id']} ({item['student_name']}): "
                    f"{item['attendance_percentage']}% "
                    f"(P:{item['present_count']} L:{item['late_count']} A:{item['absent_count']})"
                )
        if report["records"]:
            self.output_fn("Detailed Records:")
            for rec in report["records"]:
                self.output_fn(
                    f"  * {rec['date']} | {rec['student_id']} | {rec['course']} | {rec['status']}"
                )

    def handle_view_timetable(self) -> None:
        self.output_fn("\n--- Class Timetable ---")
        day = self._prompt("Filter by Day (e.g., Monday, or leave blank for full week): ")
        entries = self.manager.get_timetable(day=day or None)
        if not entries:
            self.output_fn("No timetable entries found.")
            return
        for entry in entries:
            self.output_fn(
                f"{entry.get('day', '')} | {entry.get('time', '')} | "
                f"{entry.get('course', '')} | {entry.get('room', '')} | {entry.get('instructor', '')}"
            )

    def run_once(self, choice: str) -> bool:
        """Process a single menu selection. Returns False if user chose Exit."""
        cleaned = choice.strip()
        actions = {
            "1": self.handle_register_student,
            "2": self.handle_view_all_students,
            "3": self.handle_search_student,
            "4": self.handle_record_attendance,
            "5": self.handle_attendance_report,
            "6": self.handle_view_timetable,
        }
        if cleaned == "0":
            self.output_fn("Exiting SmartCampus. Goodbye!")
            return False
        handler = actions.get(cleaned)
        if handler is None:
            self.output_fn("Invalid option. Please enter a number from 0 to 6.")
            return True
        try:
            handler()
        except CampusError as exc:
            self.output_fn(f"Error: {exc}")
        return True

    def run(self) -> None:
        """Run the interactive CLI menu loop until exit."""
        while True:
            self._print_menu()
            try:
                choice = self._prompt("Select an option (0-6): ")
                if not self.run_once(choice):
                    break
            except (EOFError, KeyboardInterrupt):
                self.output_fn("\nExiting SmartCampus. Goodbye!")
                break
