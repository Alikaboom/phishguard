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

def save_scan(connection, email, scores, verdict, features, urls):
    """
    Store one scan with its URLs in a single transaction. Returns the scan id.
    email:  {"source", "sender", "subject"} scores: {"rf", "lr", "final"} urls:   [(url, host, is_ip), etc.]
    """
    with connection:
        cursor = connection.execute(
            "INSERT INTO scans (scanned_at, source, sender, subject, score_rf, score_lr, score, verdict, features) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (now(), email.get("source"), email.get("sender"), email.get("subject"),
             scores.get("rf"), scores.get("lr"), float(scores["final"]), verdict, json.dumps(features)))
        scan_id = cursor.lastrowid
        for url, host, is_ip in urls:
            connection.execute("INSERT INTO scan_urls (scan_id, url, host, is_ip) VALUES (?, ?, ?, ?)",
                         (scan_id, url, host, int(is_ip)))
    return scan_id

def save_model_run(connection, params, metrics):
    with connection:
        cursor = connection.execute("INSERT INTO model_runs (trained_at, params, metrics) VALUES (?, ?, ?)",
                              (now(), json.dumps(params), json.dumps(metrics)))
    return cursor.lastrowid

def recent_scans(connection, limit=20, verdict=None):
    """""Return the most recent scans, optionally filtered by verdict."""
    if verdict:
        return connection.execute("SELECT * FROM scans WHERE verdict = ? ORDER BY id DESC LIMIT ?",
                            (verdict, limit)).fetchall()
    return connection.execute("SELECT * FROM scans ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

def verdict_counts(connection):
    """Return total scan counts grouped by verdict."""
    counts = {"PHISHING": 0, "SUSPICIOUS": 0, "LEGITIMATE": 0}
    for row in connection.execute("SELECT verdict, COUNT(*) AS count FROM scans GROUP BY verdict"):
        counts[row["verdict"]] = row["count"]
    return counts

def top_hosts(connection, limit=10):
    """Hosts seen most often in flagged (PHISHING or SUSPICIOUS) emails."""
    return connection.execute(
        "SELECT scan_urls.host AS host, COUNT(*) AS count, MAX(scan_urls.is_ip) AS is_ip "
        "FROM scan_urls JOIN scans ON scans.id = scan_urls.scan_id "
        "WHERE scans.verdict != 'LEGITIMATE' "
        "GROUP BY scan_urls.host ORDER BY count DESC LIMIT ?", (limit,)).fetchall()

def mark_reviewed(connection, scan_id, review):
    """Analyst feedback. Returns True if the scan existed and was updated."""
    with connection:
        cursor = connection.execute("UPDATE scans SET review = ? WHERE id = ?", (review, scan_id))
    return cursor.rowcount == 1