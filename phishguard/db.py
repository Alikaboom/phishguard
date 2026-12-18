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

SCHEMA = """
CREATE TABLE IF NOT EXISTS model_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    trained_at  TEXT NOT NULL,
    params      TEXT NOT NULL,     -- JSON: weight, thresholds
    metrics     TEXT               -- JSON: validation / test numbers
);
CREATE TABLE IF NOT EXISTS scans (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    scanned_at  TEXT NOT NULL,
    source      TEXT,              -- file path or CSV row
    sender      TEXT,
    subject     TEXT,
    score_rf    REAL,
    score_lr    REAL,
    score       REAL NOT NULL CHECK (score BETWEEN 0 AND 1),
    verdict     TEXT NOT NULL CHECK (verdict IN ('PHISHING', 'SUSPICIOUS', 'LEGITIMATE')),
    review      TEXT CHECK (review IN ('confirmed', 'false_positive')),
    features    TEXT NOT NULL      -- JSON of the structural features
);
CREATE TABLE IF NOT EXISTS scan_urls (
    scan_id     INTEGER NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    url         TEXT NOT NULL,
    host        TEXT,
    is_ip       INTEGER NOT NULL DEFAULT 0
);
"""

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