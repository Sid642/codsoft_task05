import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_PATH = BASE_DIR / "database.db"


def get_connection() -> sqlite3.Connection:
    connection = sqlite3.connect(DATABASE_PATH, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database() -> None:
    """Create necessary tables if they do not already exist."""
    with get_connection() as connection:
        cursor = connection.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                image_path TEXT NOT NULL,
                encoding BLOB NOT NULL,
                registered_at TEXT NOT NULL
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                details TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.commit()


def blob_for_encoding(encoding: np.ndarray) -> bytes:
    """Convert a NumPy face encoding to a binary blob."""
    return encoding.tobytes()


def encoding_from_blob(blob: bytes) -> np.ndarray:
    """Read a NumPy face encoding from a binary blob."""
    return np.frombuffer(blob, dtype=np.float64)


def add_user(name: str, image_path: str, encoding: np.ndarray) -> int:
    """Insert a new user into the database."""
    with get_connection() as connection:
        cursor = connection.cursor()
        cursor.execute(
            "INSERT INTO users (name, image_path, encoding, registered_at) VALUES (?, ?, ?, ?)",
            (name, image_path, blob_for_encoding(encoding), datetime.utcnow().isoformat()),
        )
        connection.commit()
        return cursor.lastrowid


def get_all_users() -> List[Dict[str, Any]]:
    """Return all registered users."""
    with get_connection() as connection:
        cursor = connection.cursor()
        cursor.execute("SELECT id, name, image_path, registered_at FROM users ORDER BY registered_at DESC")
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def get_all_encodings() -> List[Dict[str, Any]]:
    """Return registered user encodings and names for recognition."""
    with get_connection() as connection:
        cursor = connection.cursor()
        cursor.execute("SELECT id, name, encoding FROM users")
        rows = cursor.fetchall()
        return [
            {
                "id": row["id"],
                "name": row["name"],
                "encoding": encoding_from_blob(row["encoding"]),
            }
            for row in rows
        ]


def load_all_encodings() -> List[Dict[str, Any]]:
    """Alias for get_all_encodings to support application imports."""
    return get_all_encodings()


def delete_user(user_id: int) -> None:
    """Remove a user from the database."""
    with get_connection() as connection:
        cursor = connection.cursor()
        cursor.execute("DELETE FROM users WHERE id = ?", (user_id,))
        connection.commit()


def record_event(event_type: str, details: str = "") -> None:
    """Store an event such as image upload or recognition activity."""
    with get_connection() as connection:
        cursor = connection.cursor()
        cursor.execute(
            "INSERT INTO events (event_type, details, created_at) VALUES (?, ?, ?)",
            (event_type, details, datetime.utcnow().isoformat()),
        )
        connection.commit()


def get_daily_summary() -> Dict[str, int]:
    """Return daily stats for the dashboard."""
    today = datetime.utcnow().date().isoformat()
    with get_connection() as connection:
        cursor = connection.cursor()
        cursor.execute(
            "SELECT COUNT(*) AS total FROM users",
        )
        total_users = cursor.fetchone()["total"]
        cursor.execute(
            "SELECT COUNT(*) AS events_today FROM events WHERE created_at >= ?",
            (f"{today}T00:00:00",),
        )
        today_events = cursor.fetchone()["events_today"]
        return {
            "total_users": total_users,
            "events_today": today_events,
        }


def get_recognition_stats() -> Dict[str, int]:
    """Return simple recognition statistics."""
    with get_connection() as connection:
        cursor = connection.cursor()
        cursor.execute("SELECT COUNT(*) AS total_events FROM events")
        total_events = cursor.fetchone()["total_events"]
        cursor.execute("SELECT COUNT(*) AS unknown_count FROM events WHERE event_type = ?", ("unknown_face",))
        unknown_count = cursor.fetchone()["unknown_count"]
        return {
            "total_events": total_events,
            "unknown_faces": unknown_count,
        }
