"""Application entrypoint for the SmartCampus CLI."""

import os
import sys

if __package__ in (None, ""):
    _PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _PARENT not in sys.path:
        sys.path.insert(0, _PARENT)

from campus_app.cli import CampusCLI
from campus_app.manager import CampusManager
from campus_app.storage import Database


def main() -> None:
    """Initialize JSON storage, CampusManager, and launch the CLI menu."""
    database = Database()
    manager = CampusManager(database=database)
    cli = CampusCLI(manager=manager)
    cli.run()


if __name__ == "__main__":
    main()
