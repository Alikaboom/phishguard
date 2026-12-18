"""
SQLite: every scan, its features and URLs, and every training run.
All queries use ? placeholders, never string formatting (no SQL injection).
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_FILE = ROOT / "var" / "phishguard.db"

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def connect(path=None):
    """Open the client database and create the tables."""
    path = Path(path or DB_FILE)
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript(SCHEMA)
    return connection