"""
Entry point for the SmartCampus Desktop Management System Tkinter application.
"""

from campus_app.desktop_gui import SmartCampusApp


def main() -> None:
    app = SmartCampusApp()
    app.mainloop()


if __name__ == "__main__":
    main()
