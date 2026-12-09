# SmartCampus

## Project Overview
SmartCampus is a comprehensive, modern Campus Management System designed to streamline academic and administrative operations for educational institutions. It bridges students, faculty, and administration through a centralized digital platform.

## Main Features
- **Student Information System**: Manage student profiles, admissions, enrollments, and academic histories.
- **Automated Attendance Tracking**: Real-time attendance logging for classes and lectures with automated reporting.
- **Timetable & Schedule Management**: Dynamic scheduling for courses, classrooms, and faculty availability.
- **Fee Management**: Secure online fee payment processing and automated invoicing (Pending).
- **Examination & Grading**: Comprehensive exam scheduling, gradebook management, and transcript generation (Pending).
- **Real-time Notifications**: Instant alerts for announcements, deadlines, and grade updates.

## Technology Stack
- **Backend**: Node.js, Express.js
- **Frontend**: React.js, Tailwind CSS
- **Database**: PostgreSQL, Redis (Caching)
- **Authentication**: JWT, OAuth 2.0
- **DevOps & Tooling**: Docker, GitHub Actions, Nginx

## Folder Structure
```text
smart-campus/
├── backend/
│   ├── src/
│   │   ├── controllers/
│   │   ├── models/
│   │   ├── routes/
│   │   └── server.js
│   └── package.json
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   └── App.js
│   └── package.json
├── config/
│   └── settings.json
└── README.md
```

## Installation Instructions
1. Clone the repository:
   ```bash
   git clone https://github.com/smartcampus/smart-campus.git
   cd smart-campus
   ```
2. Install backend dependencies:
   ```bash
   cd backend
   npm install
   ```
3. Install frontend dependencies:
   ```bash
   cd ../frontend
   npm install
   ```
4. Configure environment variables in `.env` files for both backend and frontend.
5. Start the development servers:
   - Backend: `npm run dev`
   - Frontend: `npm start`

## Future Improvements
- Mobile application for iOS and Android
- AI-powered student performance analytics and predictive drop-out alerts
- Integration with biometric scanners for attendance
- Multi-campus enterprise support with role-based access control

## Project Status
SmartCampus is currently in prototype development status. Three core modules have been successfully completed (Student Management, Attendance Tracking, and Timetable Management), while three modules remain pending (Fee Management, Examination Management, and Notification System).

---

## Python CLI Application (Implemented Campus Management System)

The working Python CLI implementation lives in `campus_app/` using the Python standard library and JSON file persistence (`data/`).

### Implemented Application Features
- **Student Registration**: Register students with validation for ID, name, email, course, and semester, rejecting duplicate student IDs.
- **View All Students**: List all persisted students from `data/students.json`.
- **Search Student by ID**: Case-insensitive lookup of any registered student.
- **Attendance Recording**: Log or update attendance (`PRESENT`, `ABSENT`, `LATE`) with `YYYY-MM-DD` date validation and student existence checks, persisted to `data/attendance.json`.
- **Attendance Reports**: Generate overall, per-student, or course-filtered summaries with attendance percentage calculation and detailed records.
- **Timetable Viewing**: Inspect weekly class schedules from `data/timetable.json` with optional filtering by day or course.
- **Persistent JSON Storage & Error Handling**: Automatic `data/` initialization, safe JSON reads/writes, and menu-driven CLI error recovery.

### Actual Project Structure
```text
agent_challenge/
├── campus_app/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py          # Menu-driven command-line interface
│   ├── main.py         # Application entrypoint
│   ├── manager.py      # Business logic (students, attendance, reports, timetable)
│   ├── storage.py      # JSON data models and Database persistence
│   └── validators.py   # Input validation and domain exceptions
├── config/
│   └── settings.json
├── data/               # Created automatically at runtime (students.json, attendance.json, timetable.json)
├── tasks/
│   ├── completed.txt
│   └── pending.txt
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   └── test_campus_app.py
├── project_report.txt
└── README.md
```

### Installation Instructions
The SmartCampus CLI uses only the Python 3.10+ standard library. Only `pytest` is needed to run the automated test suite (already available in the repository `.venv` or via `pip install pytest`).

### Launch Commands (PowerShell)
From inside `agent_challenge/`:
```powershell
..\.venv\Scripts\python.exe -m campus_app
```
Or directly via `main.py`:
```powershell
..\.venv\Scripts\python.exe campus_app\main.py
```

### Test Execution Command (PowerShell)
From inside `agent_challenge/`:
```powershell
..\.venv\Scripts\pytest.exe -v
```
Or from the repository root (`DevPilot/`):
```powershell
.venv\Scripts\pytest.exe -v agent_challenge\tests
```

