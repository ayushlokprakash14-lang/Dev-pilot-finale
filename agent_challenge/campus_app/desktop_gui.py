"""
Tkinter Desktop GUI for SmartCampus Desktop Management System.
Provides a modern, professional multi-view interface with sidebar navigation,
dashboard analytics, student CRUD management, attendance recording and reporting,
and timetable viewing. Backed by SQLite database storage and core business logic.
"""

import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime
from typing import Optional

# Ensure project root is in sys.path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from campus_app.manager import CampusManager
from campus_app.sqlite_storage import SQLiteDatabase
from campus_app.validators import (
    ValidationError,
    DuplicateStudentError,
    StudentNotFoundError,
)


class SmartCampusApp(tk.Tk):
    """Main application window for SmartCampus Desktop Management System."""

    def __init__(self, manager: Optional[CampusManager] = None) -> None:
        super().__init__()
        self.title("SmartCampus Desktop Management System")
        self.geometry("1150x700")
        self.minsize(950, 600)

        # Initialize Business Logic Manager with SQLite backend
        self.manager = manager or CampusManager(SQLiteDatabase())

        # Configure Style and Theme
        self._setup_styles()

        # Build UI layout
        self._build_layout()

        # Load initial dashboard stats & data
        self.refresh_all()

    def _setup_styles(self) -> None:
        """Configure ttk styles for a clean, professional modern dashboard appearance."""
        self.style = ttk.Style(self)
        self.style.theme_use("clam")

        # Color Palette Constants
        self.BG_DARK = "#1E293B"      # Sidebar dark slate
        self.BG_LIGHT = "#F8FAFC"     # Main background
        self.PRIMARY = "#2563EB"      # Blue accent
        self.PRIMARY_HOVER = "#1D4ED8"
        self.TEXT_DARK = "#0F172A"
        self.TEXT_LIGHT = "#FFFFFF"
        self.CARD_BG = "#FFFFFF"
        self.BORDER_COLOR = "#CBD5E1"

        # Configure ttk styles
        self.style.configure(".", font=("Segoe UI", 10))
        self.style.configure("TFrame", background=self.BG_LIGHT)
        self.style.configure("Card.TFrame", background=self.CARD_BG, relief="solid", borderwidth=1)
        self.style.configure("Sidebar.TFrame", background=self.BG_DARK)

        # Labels
        self.style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"), background=self.BG_LIGHT, foreground=self.TEXT_DARK)
        self.style.configure("Header.TLabel", font=("Segoe UI", 14, "bold"), background=self.BG_LIGHT, foreground=self.TEXT_DARK)
        self.style.configure("SubHeader.TLabel", font=("Segoe UI", 11), background=self.BG_LIGHT, foreground="#64748B")
        self.style.configure("CardTitle.TLabel", font=("Segoe UI", 11, "bold"), background=self.CARD_BG, foreground="#475569")
        self.style.configure("CardValue.TLabel", font=("Segoe UI", 24, "bold"), background=self.CARD_BG, foreground=self.PRIMARY)
        
        # Sidebar Labels & Buttons
        self.style.configure("SidebarTitle.TLabel", font=("Segoe UI", 14, "bold"), background=self.BG_DARK, foreground=self.TEXT_LIGHT)
        self.style.configure("SidebarSub.TLabel", font=("Segoe UI", 9), background=self.BG_DARK, foreground="#94A3B8")

        # Buttons
        self.style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), background=self.PRIMARY, foreground=self.TEXT_LIGHT, padding=6)
        self.style.map("Primary.TButton", background=[("active", self.PRIMARY_HOVER)])

        self.style.configure("Danger.TButton", font=("Segoe UI", 10, "bold"), background="#DC2626", foreground=self.TEXT_LIGHT, padding=6)
        self.style.map("Danger.TButton", background=[("active", "#B91C1C")])

        self.style.configure("Secondary.TButton", font=("Segoe UI", 10), background="#E2E8F0", foreground=self.TEXT_DARK, padding=6)
        self.style.map("Secondary.TButton", background=[("active", "#CBD5E1")])

        # Treeview
        self.style.configure("Treeview", font=("Segoe UI", 10), rowheight=28, background="#FFFFFF", fieldbackground="#FFFFFF", foreground=self.TEXT_DARK)
        self.style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"), background="#E2E8F0", foreground=self.TEXT_DARK)
        self.style.map("Treeview", background=[("selected", self.PRIMARY)], foreground=[("selected", self.TEXT_LIGHT)])

    def _build_layout(self) -> None:
        """Construct sidebar navigation and main content area container."""
        # Main container split
        self.main_container = ttk.Frame(self)
        self.main_container.pack(fill=tk.BOTH, expand=True)

        # Sidebar Frame
        self.sidebar = ttk.Frame(self.main_container, style="Sidebar.TFrame", width=240)
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y)
        self.sidebar.pack_propagate(False)

        # Content Area Frame
        self.content_area = ttk.Frame(self.main_container, style="TFrame")
        self.content_area.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # Build Sidebar Components
        self._build_sidebar()

        # Build Content Views
        self._build_views()

        # Show default view (Dashboard)
        self.show_view("Dashboard")

    def _build_sidebar(self) -> None:
        """Create sidebar brand header and navigation buttons."""
        # App Title / Brand
        brand_frame = ttk.Frame(self.sidebar, style="Sidebar.TFrame")
        brand_frame.pack(fill=tk.X, padx=20, pady=25)

        ttk.Label(brand_frame, text="SmartCampus", style="SidebarTitle.TLabel").pack(anchor=tk.W)
        ttk.Label(brand_frame, text="Desktop Management", style="SidebarSub.TLabel").pack(anchor=tk.W, pady=(2, 0))

        separator = ttk.Separator(self.sidebar, orient=tk.HORIZONTAL)
        separator.pack(fill=tk.X, padx=15, pady=10)

        # Navigation Buttons
        nav_frame = ttk.Frame(self.sidebar, style="Sidebar.TFrame")
        nav_frame.pack(fill=tk.X, padx=15, pady=10)

        self.nav_buttons = {}
        views = [
            ("📊 Dashboard", "Dashboard"),
            ("🎓 Students", "Students"),
            ("📋 Attendance", "Attendance"),
            ("📅 Timetable", "Timetable"),
        ]

        for text, view_name in views:
            btn = tk.Button(
                nav_frame,
                text=text,
                font=("Segoe UI", 11),
                bg="#1E293B",
                fg="#F1F5F9",
                activebackground="#334155",
                activeforeground="#FFFFFF",
                bd=0,
                anchor="w",
                padx=15,
                pady=10,
                cursor="hand2",
                command=lambda v=view_name: self.show_view(v)
            )
            btn.pack(fill=tk.X, pady=4)
            self.nav_buttons[view_name] = btn

        # Footer info in sidebar
        footer_frame = ttk.Frame(self.sidebar, style="Sidebar.TFrame")
        footer_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=20, pady=20)
        ttk.Label(footer_frame, text="SQLite Powered\nVersion 2.0.0", style="SidebarSub.TLabel").pack(anchor=tk.W)

    def _build_views(self) -> None:
        """Initialize all view frames inside the content area."""
        self.views = {}

        for view_name in ["Dashboard", "Students", "Attendance", "Timetable"]:
            frame = ttk.Frame(self.content_area, style="TFrame")
            # We use grid or pack when showing
            self.views[view_name] = frame

        self._build_dashboard_view(self.views["Dashboard"])
        self._build_students_view(self.views["Students"])
        self._build_attendance_view(self.views["Attendance"])
        self._build_timetable_view(self.views["Timetable"])

    def show_view(self, view_name: str) -> None:
        """Switch active view in content area and update sidebar button highlights."""
        for name, frame in self.views.items():
            frame.pack_forget()

        self.views[view_name].pack(fill=tk.BOTH, expand=True, padx=25, pady=20)

        # Highlight active sidebar button
        for name, btn in self.nav_buttons.items():
            if name == view_name:
                btn.config(bg="#3B82F6", fg="#FFFFFF", font=("Segoe UI", 11, "bold"))
            else:
                btn.config(bg="#1E293B", fg="#F1F5F9", font=("Segoe UI", 11))

        # Refresh view data when selected
        if view_name == "Dashboard":
            self.refresh_dashboard()
        elif view_name == "Students":
            self.refresh_students_list()
        elif view_name == "Attendance":
            self.refresh_attendance_view()
        elif view_name == "Timetable":
            self.refresh_timetable_view()

    def refresh_all(self) -> None:
        """Refresh data across all modules."""
        self.refresh_dashboard()

    # ==================== 1. DASHBOARD VIEW ====================
    def _build_dashboard_view(self, parent: ttk.Frame) -> None:
        # Header
        header_frame = ttk.Frame(parent, style="TFrame")
        header_frame.pack(fill=tk.X, pady=(0, 20))
        ttk.Label(header_frame, text="Dashboard Overview", style="Title.TLabel").pack(side=tk.LEFT)
        ttk.Button(header_frame, text="🔄 Refresh", style="Secondary.TButton", command=self.refresh_all).pack(side=tk.RIGHT)

        # Metrics Cards Container (3 Cards)
        cards_frame = ttk.Frame(parent, style="TFrame")
        cards_frame.pack(fill=tk.X, pady=(0, 25))
        cards_frame.columnconfigure((0, 1, 2), weight=1, uniform="card")

        # Card 1: Total Students
        self.card_students_val, self.card_students_frame = self._create_metric_card(cards_frame, 0, "Total Registered Students", "0")
        # Card 2: Total Attendance Records
        self.card_attendance_val, self.card_attendance_frame = self._create_metric_card(cards_frame, 1, "Total Attendance Records", "0")
        # Card 3: Average Attendance %
        self.card_percent_val, self.card_percent_frame = self._create_metric_card(cards_frame, 2, "Average Attendance %", "0.0%")

        # Recent Registrations Section
        recent_frame = ttk.Frame(parent, style="TFrame")
        recent_frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(recent_frame, text="Recent Student Registrations", style="Header.TLabel").pack(anchor=tk.W, pady=(0, 10))

        # Table for recent students
        cols = ("ID", "Name", "Email", "Course", "Semester")
        self.dash_tree = ttk.Treeview(recent_frame, columns=cols, show="headings", height=8)
        for col in cols:
            self.dash_tree.heading(col, text=col)
            self.dash_tree.column(col, width=150, anchor=tk.W)
        self.dash_tree.column("ID", width=100)
        self.dash_tree.column("Semester", width=80)

        scrollbar = ttk.Scrollbar(recent_frame, orient=tk.VERTICAL, command=self.dash_tree.yview)
        self.dash_tree.configure(yscrollcommand=scrollbar.set)

        self.dash_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    def _create_metric_card(self, parent: ttk.Frame, col: int, title: str, initial_val: str):
        card = ttk.Frame(parent, style="Card.TFrame", padding=15)
        card.grid(row=0, column=col, sticky="nsew", padx=8)

        ttk.Label(card, text=title, style="CardTitle.TLabel").pack(anchor=tk.W, pady=(0, 5))
        val_label = ttk.Label(card, text=initial_val, style="CardValue.TLabel")
        val_label.pack(anchor=tk.W)
        return val_label, card

    def refresh_dashboard(self) -> None:
        try:
            students = self.manager.get_all_students()
            report = self.manager.get_attendance_report()

            total_students = len(students)
            total_records = report["total_records"]
            avg_percent = report["attendance_percentage"]

            self.card_students_val.config(text=str(total_students))
            self.card_attendance_val.config(text=str(total_records))
            self.card_percent_val.config(text=f"{avg_percent:.1f}%")

            # Populate recent registrations (last 10 students)
            for item in self.dash_tree.get_children():
                self.dash_tree.delete(item)

            for s in list(reversed(students))[:10]:
                self.dash_tree.insert("", tk.END, values=(s.student_id, s.name, s.email, s.course, s.semester))
        except Exception as e:
            messagebox.showerror("Database Error", f"Failed to refresh dashboard: {e}")

    # ==================== 2. STUDENT MANAGEMENT VIEW ====================
    def _build_students_view(self, parent: ttk.Frame) -> None:
        # Header
        header_frame = ttk.Frame(parent, style="TFrame")
        header_frame.pack(fill=tk.X, pady=(0, 15))
        ttk.Label(header_frame, text="Student Management", style="Title.TLabel").pack(side=tk.LEFT)

        action_frame = ttk.Frame(header_frame, style="TFrame")
        action_frame.pack(side=tk.RIGHT)

        ttk.Button(action_frame, text="➕ Register Student", style="Primary.TButton", command=self.open_register_student_dialog).pack(side=tk.LEFT, padx=5)
        ttk.Button(action_frame, text="✏️ Edit Selected", style="Secondary.TButton", command=self.open_edit_student_dialog).pack(side=tk.LEFT, padx=5)
        ttk.Button(action_frame, text="🗑️ Delete", style="Danger.TButton", command=self.delete_selected_student).pack(side=tk.LEFT, padx=5)

        # Search & Filter Toolbar
        search_frame = ttk.Frame(parent, style="TFrame")
        search_frame.pack(fill=tk.X, pady=(0, 15))

        ttk.Label(search_frame, text="Search by ID or Name:", style="SubHeader.TLabel").pack(side=tk.LEFT, padx=(0, 10))
        self.student_search_var = tk.StringVar()
        self.student_search_var.trace("w", lambda *args: self.filter_students_table())
        search_entry = ttk.Entry(search_frame, textvariable=self.student_search_var, width=30, font=("Segoe UI", 10))
        search_entry.pack(side=tk.LEFT, padx=(0, 10))

        ttk.Button(search_frame, text="Clear Search", style="Secondary.TButton", command=lambda: self.student_search_var.set("")).pack(side=tk.LEFT)

        # Table Frame
        table_frame = ttk.Frame(parent, style="TFrame")
        table_frame.pack(fill=tk.BOTH, expand=True)

        cols = ("ID", "Full Name", "Email", "Course", "Semester")
        self.student_tree = ttk.Treeview(table_frame, columns=cols, show="headings", height=15)
        for col in cols:
            self.student_tree.heading(col, text=col)
            self.student_tree.column(col, width=160, anchor=tk.W)
        self.student_tree.column("ID", width=110)
        self.student_tree.column("Semester", width=90)

        student_scroll = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.student_tree.yview)
        self.student_tree.configure(yscrollcommand=student_scroll.set)

        self.student_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        student_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # Double click to edit
        self.student_tree.bind("<Double-1>", lambda event: self.open_edit_student_dialog())

    def refresh_students_list(self) -> None:
        self.filter_students_table()

    def filter_students_table(self) -> None:
        try:
            for item in self.student_tree.get_children():
                self.student_tree.delete(item)

            query = self.student_search_var.get().strip().lower()
            students = self.manager.get_all_students()

            for s in students:
                if not query or query in s.student_id.lower() or query in s.name.lower() or query in s.email.lower() or query in s.course.lower():
                    self.student_tree.insert("", tk.END, values=(s.student_id, s.name, s.email, s.course, s.semester))
        except Exception as e:
            messagebox.showerror("Database Error", f"Failed to load students: {e}")

    def open_register_student_dialog(self) -> None:
        StudentDialog(self, title="Register New Student", mode="register", manager=self.manager, callback=self.refresh_all_views)

    def open_edit_student_dialog(self) -> None:
        selected = self.student_tree.selection()
        if not selected:
            messagebox.showwarning("Selection Required", "Please select a student to edit.")
            return
        values = self.student_tree.item(selected[0], "values")
        student_id = values[0]
        student = self.manager.search_student_by_id(student_id)
        if not student:
            messagebox.showerror("Error", f"Student {student_id} not found.")
            return
        StudentDialog(self, title="Edit Student Information", mode="edit", student=student, manager=self.manager, callback=self.refresh_all_views)

    def delete_selected_student(self) -> None:
        selected = self.student_tree.selection()
        if not selected:
            messagebox.showwarning("Selection Required", "Please select a student to delete.")
            return
        values = self.student_tree.item(selected[0], "values")
        student_id = values[0]
        student_name = values[1]

        if messagebox.askyesno("Confirm Deletion", f"Are you sure you want to delete student '{student_name}' ({student_id})?\nThis will also remove all associated attendance records.", icon="warning"):
            try:
                self.manager.delete_student(student_id)
                messagebox.showinfo("Success", f"Student '{student_name}' deleted successfully.")
                self.refresh_all_views()
            except Exception as e:
                messagebox.showerror("Error", f"Failed to delete student: {e}")

    def refresh_all_views(self) -> None:
        self.refresh_dashboard()
        self.refresh_students_list()
        self.refresh_attendance_view()


    # ==================== 3. ATTENDANCE MANAGEMENT VIEW ====================
    def _build_attendance_view(self, parent: ttk.Frame) -> None:
        # Header
        header_frame = ttk.Frame(parent, style="TFrame")
        header_frame.pack(fill=tk.X, pady=(0, 15))
        ttk.Label(header_frame, text="Attendance Management", style="Title.TLabel").pack(side=tk.LEFT)
        ttk.Button(header_frame, text="➕ Record Attendance", style="Primary.TButton", command=self.open_record_attendance_dialog).pack(side=tk.RIGHT)

        # Main Split: Top summary / controls, Bottom History Table
        top_ctrl = ttk.Frame(parent, style="TFrame")
        top_ctrl.pack(fill=tk.X, pady=(0, 15))

        ttk.Label(top_ctrl, text="Filter by Course:", style="SubHeader.TLabel").pack(side=tk.LEFT, padx=(0, 10))
        self.att_course_var = tk.StringVar(value="All Courses")
        self.att_course_combo = ttk.Combobox(top_ctrl, textvariable=self.att_course_var, state="readonly", width=25, font=("Segoe UI", 10))
        self.att_course_combo.pack(side=tk.LEFT, padx=(0, 15))
        self.att_course_combo.bind("<<ComboboxSelected>>", lambda e: self.refresh_attendance_view())

        ttk.Button(top_ctrl, text="Reset Filters", style="Secondary.TButton", command=self.reset_attendance_filters).pack(side=tk.LEFT)

        # Summary Stats Banner Frame
        self.att_stats_frame = ttk.Frame(parent, style="Card.TFrame", padding=12)
        self.att_stats_frame.pack(fill=tk.X, pady=(0, 15))

        self.att_summary_label = ttk.Label(self.att_stats_frame, text="Total Records: 0 | Present: 0 | Absent: 0 | Late: 0 | Overall Percentage: 0.0%", font=("Segoe UI", 11, "bold"), background="#FFFFFF", foreground="#0F172A")
        self.att_summary_label.pack(anchor=tk.W)

        # Attendance Table
        table_frame = ttk.Frame(parent, style="TFrame")
        table_frame.pack(fill=tk.BOTH, expand=True)

        cols = ("Record ID", "Student ID", "Student Name", "Date", "Status", "Course")
        self.att_tree = ttk.Treeview(table_frame, columns=cols, show="headings", height=13)
        for col in cols:
            self.att_tree.heading(col, text=col)
            self.att_tree.column(col, width=140, anchor=tk.W)
        self.att_tree.column("Record ID", width=90)
        self.att_tree.column("Student ID", width=110)
        self.att_tree.column("Status", width=100)

        att_scroll = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.att_tree.yview)
        self.att_tree.configure(yscrollcommand=att_scroll.set)

        self.att_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        att_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    def refresh_attendance_view(self) -> None:
        try:
            # Populate course combobox
            courses = sorted(list(set(s.course for s in self.manager.get_all_students())))
            combo_values = ["All Courses"] + courses
            self.att_course_combo['values'] = combo_values
            if self.att_course_var.get() not in combo_values:
                self.att_course_var.set("All Courses")

            selected_course = self.att_course_var.get()
            course_filter = None if selected_course == "All Courses" else selected_course

            report = self.manager.get_attendance_report(course=course_filter)
            
            # Update summary text
            total = report["total_records"]
            present = report["present_count"]
            absent = report["absent_count"]
            late = report["late_count"]
            pct = report["attendance_percentage"]

            self.att_summary_label.config(
                text=f"Total Records: {total}   |   🟢 Present: {present}   |   🔴 Absent: {absent}   |   🟡 Late: {late}   |   📊 Attendance Rate: {pct:.1f}%"
            )

            # Populate table
            for item in self.att_tree.get_children():
                self.att_tree.delete(item)

            students_map = {s.student_id.lower(): s.name for s in self.manager.get_all_students()}
            for r in report["records"]:
                s_name = students_map.get(r["student_id"].lower(), "Unknown Student")
                self.att_tree.insert("", tk.END, values=(r["record_id"], r["student_id"], s_name, r["date"], r["status"], r["course"]))
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load attendance records: {e}")

    def reset_attendance_filters(self) -> None:
        self.att_course_var.set("All Courses")
        self.refresh_attendance_view()

    def open_record_attendance_dialog(self) -> None:
        AttendanceDialog(self, manager=self.manager, callback=self.refresh_all_views)


    # ==================== 4. TIMETABLE VIEW ====================
    def _build_timetable_view(self, parent: ttk.Frame) -> None:
        # Header
        header_frame = ttk.Frame(parent, style="TFrame")
        header_frame.pack(fill=tk.X, pady=(0, 15))
        ttk.Label(header_frame, text="Weekly Timetable", style="Title.TLabel").pack(side=tk.LEFT)

        # Filters toolbar
        filter_frame = ttk.Frame(parent, style="TFrame")
        filter_frame.pack(fill=tk.X, pady=(0, 15))

        ttk.Label(filter_frame, text="Filter by Day:", style="SubHeader.TLabel").pack(side=tk.LEFT, padx=(0, 8))
        self.tt_day_var = tk.StringVar(value="All Days")
        self.tt_day_combo = ttk.Combobox(filter_frame, textvariable=self.tt_day_var, state="readonly", values=["All Days", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"], width=15, font=("Segoe UI", 10))
        self.tt_day_combo.pack(side=tk.LEFT, padx=(0, 20))
        self.tt_day_combo.bind("<<ComboboxSelected>>", lambda e: self.refresh_timetable_view())

        ttk.Label(filter_frame, text="Filter by Course:", style="SubHeader.TLabel").pack(side=tk.LEFT, padx=(0, 8))
        self.tt_course_var = tk.StringVar(value="")
        self.tt_course_entry = ttk.Entry(filter_frame, textvariable=self.tt_course_var, width=25, font=("Segoe UI", 10))
        self.tt_course_entry.pack(side=tk.LEFT, padx=(0, 15))
        self.tt_course_entry.bind("<KeyRelease>", lambda e: self.refresh_timetable_view())

        ttk.Button(filter_frame, text="Reset", style="Secondary.TButton", command=self.reset_timetable_filters).pack(side=tk.LEFT)

        # Timetable Table
        table_frame = ttk.Frame(parent, style="TFrame")
        table_frame.pack(fill=tk.BOTH, expand=True)

        cols = ("Day", "Time", "Course", "Room", "Instructor")
        self.tt_tree = ttk.Treeview(table_frame, columns=cols, show="headings", height=15)
        for col in cols:
            self.tt_tree.heading(col, text=col)
            self.tt_tree.column(col, width=180, anchor=tk.W)
        self.tt_tree.column("Day", width=120)
        self.tt_tree.column("Time", width=180)
        self.tt_tree.column("Room", width=100)

        tt_scroll = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.tt_tree.yview)
        self.tt_tree.configure(yscrollcommand=tt_scroll.set)

        self.tt_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tt_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    def refresh_timetable_view(self) -> None:
        try:
            for item in self.tt_tree.get_children():
                self.tt_tree.delete(item)

            day_val = self.tt_day_var.get()
            day_filter = None if day_val == "All Days" else day_val
            course_filter = self.tt_course_var.get().strip() or None

            entries = self.manager.get_timetable(day=day_filter, course=course_filter)
            for entry in entries:
                self.tt_tree.insert("", tk.END, values=(entry["day"], entry["time"], entry["course"], entry["room"], entry["instructor"]))
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load timetable: {e}")

    def reset_timetable_filters(self) -> None:
        self.tt_day_var.set("All Days")
        self.tt_course_var.set("")
        self.refresh_timetable_view()


# ==================== DIALOG WINDOWS ====================

class StudentDialog(tk.Toplevel):
    """Modal dialog for registering or editing student information with validation."""

    def __init__(self, parent, title: str, mode: str, manager: CampusManager, student=None, callback=None) -> None:
        super().__init__(parent)
        self.title(title)
        self.geometry("450x420")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        self.mode = mode
        self.manager = manager
        self.student = student
        self.callback = callback

        self._build_form()
        if mode == "edit" and student:
            self._populate_form()

    def _build_form(self) -> None:
        container = ttk.Frame(self, padding=20)
        container.pack(fill=tk.BOTH, expand=True)

        fields = [
            ("Student ID *", "student_id_var"),
            ("Full Name *", "name_var"),
            ("Email Address *", "email_var"),
            ("Course *", "course_var"),
            ("Semester (1-8) *", "semester_var")
        ]

        self.form_vars = {}
        for i, (label_text, var_name) in enumerate(fields):
            ttk.Label(container, text=label_text, font=("Segoe UI", 10, "bold")).grid(row=i*2, column=0, sticky=tk.W, pady=(5, 2))
            var = tk.StringVar()
            self.form_vars[var_name] = var
            entry = ttk.Entry(container, textvariable=var, width=45, font=("Segoe UI", 10))
            entry.grid(row=i*2+1, column=0, sticky=tk.W, pady=(0, 10))

        btn_frame = ttk.Frame(container)
        btn_frame.grid(row=10, column=0, sticky=tk.E, pady=(15, 0))

        ttk.Button(btn_frame, text="Cancel", style="Secondary.TButton", command=self.destroy).pack(side=tk.RIGHT, padx=(10, 0))
        ttk.Button(btn_frame, text="Save Student" if self.mode == "register" else "Update Student", style="Primary.TButton", command=self.save).pack(side=tk.RIGHT)

    def _populate_form(self) -> None:
        self.form_vars["student_id_var"].set(self.student.student_id)
        self.form_vars["name_var"].set(self.student.name)
        self.form_vars["email_var"].set(self.student.email)
        self.form_vars["course_var"].set(self.student.course)
        self.form_vars["semester_var"].set(self.student.semester)

    def save(self) -> None:
        sid = self.form_vars["student_id_var"].get()
        name = self.form_vars["name_var"].get()
        email = self.form_vars["email_var"].get()
        course = self.form_vars["course_var"].get()
        semester = self.form_vars["semester_var"].get()

        try:
            if self.mode == "register":
                self.manager.register_student(sid, name, email, course, semester)
                messagebox.showinfo("Success", f"Student '{name}' registered successfully.")
            else:
                original_id = self.student.student_id
                self.manager.update_student(original_id, sid, name, email, course, semester)
                messagebox.showinfo("Success", f"Student '{name}' updated successfully.")

            if self.callback:
                self.callback()
            self.destroy()
        except (ValidationError, DuplicateStudentError, Exception) as e:
            messagebox.ValidationError = messagebox.showerror("Validation Error", str(e))


class AttendanceDialog(tk.Toplevel):
    """Modal dialog for recording student attendance."""

    def __init__(self, parent, manager: CampusManager, callback=None) -> None:
        super().__init__(parent)
        self.title("Record Student Attendance")
        self.geometry("440x350")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        self.manager = manager
        self.callback = callback

        self._build_form()

    def _build_form(self) -> None:
        container = ttk.Frame(self, padding=20)
        container.pack(fill=tk.BOTH, expand=True)

        # Student Selection
        ttk.Label(container, text="Select Student *", font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, pady=(0, 2))
        students = self.manager.get_all_students()
        self.student_map = {f"{s.name} ({s.student_id}) - {s.course}": s.student_id for s in students}
        student_display_list = list(self.student_map.keys())

        self.student_var = tk.StringVar()
        self.student_combo = ttk.Combobox(container, textvariable=self.student_var, state="readonly", values=student_display_list, width=45, font=("Segoe UI", 10))
        self.student_combo.pack(anchor=tk.W, pady=(0, 10))
        if student_display_list:
            self.student_combo.current(0)

        # Date Entry (YYYY-MM-DD)
        ttk.Label(container, text="Date (YYYY-MM-DD) *", font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, pady=(0, 2))
        self.date_var = tk.StringVar(value=datetime.now().strftime("%Y-%m-%d"))
        ttk.Entry(container, textvariable=self.date_var, width=47, font=("Segoe UI", 10)).pack(anchor=tk.W, pady=(0, 10))

        # Status Selection
        ttk.Label(container, text="Attendance Status *", font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, pady=(0, 2))
        self.status_var = tk.StringVar(value="PRESENT")
        status_combo = ttk.Combobox(container, textvariable=self.status_var, state="readonly", values=["PRESENT", "ABSENT", "LATE"], width=45, font=("Segoe UI", 10))
        status_combo.pack(anchor=tk.W, pady=(0, 10))

        # Course
        ttk.Label(container, text="Course *", font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, pady=(0, 2))
        self.course_var = tk.StringVar()
        self.course_entry = ttk.Entry(container, textvariable=self.course_var, width=47, font=("Segoe UI", 10))
        self.course_entry.pack(anchor=tk.W, pady=(0, 15))

        # Auto-fill course when student changes
        self.student_combo.bind("<<ComboboxSelected>>", self._on_student_selected)
        if student_display_list:
            self._on_student_selected(None)

        # Buttons
        btn_frame = ttk.Frame(container)
        btn_frame.pack(fill=tk.X, pady=(5, 0))

        ttk.Button(btn_frame, text="Cancel", style="Secondary.TButton", command=self.destroy).pack(side=tk.RIGHT, padx=(10, 0))
        ttk.Button(btn_frame, text="Record Attendance", style="Primary.TButton", command=self.save).pack(side=tk.RIGHT)

    def _on_student_selected(self, event) -> None:
        display_str = self.student_var.get()
        sid = self.student_map.get(display_str)
        if sid:
            student = self.manager.search_student_by_id(sid)
            if student:
                self.course_var.set(student.course)

    def save(self) -> None:
        display_str = self.student_var.get()
        sid = self.student_map.get(display_str)
        if not sid:
            messagebox.showwarning("Validation Error", "Please select a valid student.")
            return

        date_str = self.date_var.get()
        status_str = self.status_var.get()
        course_str = self.course_var.get()

        try:
            self.manager.record_attendance(sid, date_str, status_str, course_str)
            messagebox.showinfo("Success", f"Attendance successfully recorded for student ID {sid}.")
            if self.callback:
                self.callback()
            self.destroy()
        except (ValidationError, StudentNotFoundError, Exception) as e:
            messagebox.showerror("Validation Error", str(e))


if __name__ == "__main__":
    app = SmartCampusApp()
    app.mainloop()
