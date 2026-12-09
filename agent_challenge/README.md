# SmartCampus Desktop Management System

A professional, fully functional desktop application for university campus administration, built with Python, Tkinter, SQLite, and Pytest.

---

## 1. Project Structure

```text
agent_challenge/
├── campus_app/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py               # Existing CLI application (fully preserved)
│   ├── desktop_gui.py       # Tkinter desktop GUI (dashboard, students, attendance, timetable)
│   ├── desktop_main.py      # Entry point for desktop app
│   ├── manager.py           # Core business logic layer (CampusManager)
│   ├── sqlite_storage.py    # SQLite relational database storage backend
│   ├── storage.py           # JSON storage backend (preserved for CLI/tests)
│   └── validators.py        # Input validation and custom exceptions
├── data/
│   └── smartcampus.db       # Persistent SQLite database file
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_campus_app.py   # Automated tests for core logic & CLI
│   └── test_sqlite_desktop.py # Automated tests for SQLite DB, CRUD, and persistence
├── README.md                # This documentation file
└── requirements.txt         # Project dependencies
```

---

## 2. Features Implemented

1. **Modern Professional Dashboard**:
   - Application title and sidebar navigation.
   - Real-time metric cards displaying **Total Registered Students**, **Total Attendance Records**, and **Average Attendance Percentage**.
   - Recent student registrations summary table.

2. **Student Management**:
   - Register new students with validation.
   - View all students in an interactive sortable/filterable table.
   - Search students dynamically by ID or name.
   - Edit student information with duplicate ID rejection.
   - Delete students (with confirmation dialog and cascading attendance record deletion).
   - Robust input validation for email formats, required fields, and valid semesters (1–8).

3. **Attendance Management**:
   - Record student attendance selecting student, date (YYYY-MM-DD), status (`PRESENT`, `ABSENT`, `LATE`), and course.
   - Prevent duplicate attendance entries for the same student on the same date and course (via SQLite unique constraints and UPSERT).
   - Filter attendance by course.
   - Real-time calculation of attendance percentages and breakdown counts.

4. **Timetable**:
   - View weekly timetable entries.
   - Filter by day of the week and course name/keyword.
   - Display subject/course, time slot, room, and instructor.

5. **Security & Reliability**:
   - Parameterized SQL queries preventing SQL injection.
   - Automatic database schema initialization and default timetable seeding.
   - Graceful error handling with informative message boxes.
   - Confirmation dialogs for destructive actions (e.g., student deletion).

---

## 3. Database Schema

The SQLite database (`data/smartcampus.db`) consists of three relational tables:

### `students`
| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `student_id` | TEXT | PRIMARY KEY | Unique student identifier |
| `name` | TEXT | NOT NULL | Full name of the student |
| `email` | TEXT | NOT NULL | Valid email address |
| `course` | TEXT | NOT NULL | Enrolled degree course |
| `semester` | TEXT | NOT NULL | Current semester (1–8) |
| `created_at` | TIMESTAMP | DEFAULT CURRENT_TIMESTAMP | Registration timestamp |

### `attendance`
| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `record_id` | INTEGER | PRIMARY KEY AUTOINCREMENT | Unique record ID |
| `student_id` | TEXT | NOT NULL, FOREIGN KEY (`students`) ON DELETE CASCADE | Student reference |
| `date` | TEXT | NOT NULL | Date of attendance (YYYY-MM-DD) |
| `status` | TEXT | NOT NULL | `PRESENT`, `ABSENT`, or `LATE` |
| `course` | TEXT | NOT NULL | Course name |
| | | `UNIQUE(student_id, date, course)` | Prevents duplicate entries |

### `timetable`
| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `timetable_id` | INTEGER | PRIMARY KEY AUTOINCREMENT | Unique timetable entry ID |
| `day` | TEXT | NOT NULL | Day of the week (Monday–Friday) |
| `time` | TEXT | NOT NULL | Time slot |
| `course` | TEXT | NOT NULL | Course title |
| `room` | TEXT | NOT NULL | Classroom/Lab number |
| `instructor` | TEXT | NOT NULL | Faculty instructor name |

---

## 4. Test Instructions & Automated Results

The automated test suite uses `pytest` and covers student CRUD operations, duplicate rejection, input validation, attendance tracking, duplicate attendance prevention, percentage calculation, timetable retrieval, and database persistence across connection restarts.

### Running Tests
To run the complete test suite from the repository root:
```bash
pytest agent_challenge/tests/
```

### Test Coverage Summary
- `test_register_view_and_search_students`: Verified.
- `test_duplicate_student_id_rejection`: Verified.
- `test_register_student_rejects_invalid_inputs`: Verified.
- `test_sqlite_attendance_recording_and_percentage`: Verified.
- `test_sqlite_timetable_retrieval`: Verified.
- `test_sqlite_persistence_across_reopen`: Verified.
- `test_cli_menu_end_to_end_and_error_recovery`: Verified (CLI fully preserved and working).

---

## 5. Exact Launch Commands

### Launch Desktop Application:
```bash
python agent_challenge/campus_app/desktop_main.py
```

### Launch CLI Application (Preserved):
```bash
python agent_challenge/campus_app/main.py
```

---

## 6. Known Limitations
- The desktop GUI runs as a local Tkinter desktop application (requires a graphical display environment).
- Timetable records are currently managed via the pre-seeded default relational schema and filtering (custom timetable CRUD is planned for version 2.1).
