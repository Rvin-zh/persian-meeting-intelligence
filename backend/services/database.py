"""SQLite schema and connection helpers for meeting persistence."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA_VERSION = 4

MEETINGS_DDL = """
CREATE TABLE IF NOT EXISTS meetings (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    transcript TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    title_en TEXT NOT NULL DEFAULT '',
    key_points_json TEXT NOT NULL DEFAULT '[]',
    decisions_json TEXT NOT NULL DEFAULT '[]',
    tasks_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'upload',
    language TEXT NOT NULL DEFAULT 'fa',
    privacy_audit_json TEXT NOT NULL DEFAULT '{}'
);
"""

FTS_DDL = """
CREATE VIRTUAL TABLE IF NOT EXISTS meetings_fts USING fts5(
    meeting_id UNINDEXED,
    title,
    summary,
    tokenize='unicode61'
);
"""

APP_META_DDL = """
CREATE TABLE IF NOT EXISTS app_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

SPEAKER_MAP_DDL = """
CREATE TABLE IF NOT EXISTS speaker_jira_map (
    speaker_name TEXT PRIMARY KEY,
    jira_account_id TEXT NOT NULL,
    jira_display_name TEXT NOT NULL DEFAULT ''
);
"""

JIRA_APPROVAL_QUEUE_DDL = """
CREATE TABLE IF NOT EXISTS jira_approval_queue (
    id TEXT PRIMARY KEY,
    meeting_id TEXT NOT NULL,
    task_index INTEGER NOT NULL,
    summary TEXT NOT NULL,
    description TEXT NOT NULL,
    priority TEXT NOT NULL DEFAULT 'Medium',
    assignee_account_id TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    confidence REAL NOT NULL DEFAULT 0.0,
    contains_pii INTEGER NOT NULL DEFAULT 0,
    reasons_json TEXT NOT NULL DEFAULT '[]',
    reviewer TEXT NOT NULL DEFAULT '',
    decision_note TEXT NOT NULL DEFAULT '',
    jira_key TEXT,
    created_at TEXT NOT NULL,
    decided_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_approval_meeting ON jira_approval_queue(meeting_id, status);
"""


def _column_names(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {row[1] for row in rows}


def migrate_schema(conn: sqlite3.Connection) -> None:
    cols = _column_names(conn, "meetings")
    if "meeting_type" not in cols:
        conn.execute(
            "ALTER TABLE meetings ADD COLUMN meeting_type TEXT NOT NULL DEFAULT 'general'"
        )
    if "tags_json" not in cols:
        conn.execute(
            "ALTER TABLE meetings ADD COLUMN tags_json TEXT NOT NULL DEFAULT '[]'"
        )
    if "project_key" not in cols:
        conn.execute(
            "ALTER TABLE meetings ADD COLUMN project_key TEXT NOT NULL DEFAULT ''"
        )
    if "privacy_audit_json" not in cols:
        conn.execute(
            "ALTER TABLE meetings ADD COLUMN privacy_audit_json TEXT NOT NULL DEFAULT '{}'"
        )
    if "language" not in cols:
        conn.execute(
            "ALTER TABLE meetings ADD COLUMN language TEXT NOT NULL DEFAULT 'fa'"
        )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_meetings_created_at ON meetings(created_at DESC)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_meetings_type ON meetings(meeting_type)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_meetings_project ON meetings(project_key)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_meetings_language ON meetings(language)"
    )
    conn.executescript(FTS_DDL + SPEAKER_MAP_DDL + JIRA_APPROVAL_QUEUE_DDL)


def init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with connect(db_path) as conn:
        conn.executescript(MEETINGS_DDL + APP_META_DDL)
        migrate_schema(conn)
        conn.execute(
            "INSERT OR IGNORE INTO app_meta (key, value) VALUES (?, ?)",
            ("schema_version", str(SCHEMA_VERSION)),
        )
        conn.commit()


@contextmanager
def connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
    finally:
        conn.close()


def get_meta(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM app_meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO app_meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def dumps_json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False)
