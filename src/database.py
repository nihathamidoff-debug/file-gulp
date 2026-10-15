"""Database layer for FileGulp user authentication and history management.
Uses SQLite to store registered users (Google, Apple, Email), active sessions,
and user translation history.
"""

import os
import sqlite3
import hashlib
import hmac
import secrets
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List

# Default path to SQLite database: pdftranslator/data/filegulp.db
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DEFAULT_DB_PATH = os.path.join(DATA_DIR, "filegulp.db")


def get_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Return an open SQLite database connection with row factory enabled."""
    target_path = db_path or DEFAULT_DB_PATH
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    conn = sqlite3.connect(target_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """Initialize database tables if they do not already exist."""
    conn = get_db_connection(db_path)
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL COLLATE NOCASE,
                name TEXT NOT NULL,
                provider TEXT NOT NULL DEFAULT 'email',
                provider_user_id TEXT,
                avatar_url TEXT,
                password_hash TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                expires_at TIMESTAMP NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                filename TEXT NOT NULL,
                pages INTEGER DEFAULT 1,
                size_bytes INTEGER DEFAULT 0,
                download_url TEXT,
                preview_text TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # Indexes for fast lookups
        conn.execute("CREATE INDEX IF NOT EXISTS idx_users_email ON users(email)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_token ON sessions(token)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_history_user ON user_history(user_id)")
    conn.close()


# ── Password Hashing Helpers ──────────────────────────────────────────

def hash_password(password: str) -> str:
    """Hash password using PBKDF2-HMAC-SHA256 with a random salt."""
    salt = secrets.token_bytes(16)
    key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100000)
    return f"{salt.hex()}:{key.hex()}"


def verify_password(password: str, stored_hash: Optional[str]) -> bool:
    """Verify password against stored salt:key hash in constant time."""
    if not stored_hash or ":" not in stored_hash:
        return False
    try:
        salt_hex, key_hex = stored_hash.split(":", 1)
        salt = bytes.fromhex(salt_hex)
        expected_key = bytes.fromhex(key_hex)
        candidate_key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100000)
        return hmac.compare_digest(candidate_key, expected_key)
    except Exception:
        return False


def _format_user_dict(row: sqlite3.Row) -> Dict[str, Any]:
    """Helper to convert sqlite row to clean dict without password_hash."""
    return {
        "id": row["id"],
        "email": row["email"],
        "name": row["name"],
        "provider": row["provider"],
        "provider_user_id": row["provider_user_id"],
        "avatar_url": row["avatar_url"],
        "created_at": str(row["created_at"]),
        "last_login_at": str(row["last_login_at"]),
    }


# ── User Account Operations ───────────────────────────────────────────

def get_user_by_id(user_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Retrieve user by ID."""
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE id = ?", (user_id,))
    row = cur.fetchone()
    conn.close()
    return _format_user_dict(row) if row else None


def get_user_by_email(email: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Retrieve user by email."""
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE email = ?", (email.strip(),))
    row = cur.fetchone()
    conn.close()
    return _format_user_dict(row) if row else None


def create_or_update_oauth_user(
    email: str,
    name: str,
    provider: str,
    provider_user_id: Optional[str] = None,
    avatar_url: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Create or update a user logging in via OAuth (Google or Apple).
    If user exists with that email, updates last_login_at and provider info.
    If not, creates a new user in the database.
    """
    clean_email = email.strip().lower()
    clean_name = name.strip() or clean_email.split("@")[0].title()
    clean_provider = provider.strip().lower()

    conn = get_db_connection(db_path)
    with conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE email = ?", (clean_email,))
        existing = cur.fetchone()

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if existing:
            # Update user info and last login
            new_avatar = avatar_url or existing["avatar_url"]
            new_pid = provider_user_id or existing["provider_user_id"]
            cur.execute("""
                UPDATE users
                SET name = COALESCE(NULLIF(?, ''), name),
                    provider_user_id = COALESCE(?, provider_user_id),
                    avatar_url = ?,
                    last_login_at = ?
                WHERE id = ?
            """, (clean_name, new_pid, new_avatar, now_str, existing["id"]))
            user_id = existing["id"]
        else:
            # Create new user
            cur.execute("""
                INSERT INTO users (email, name, provider, provider_user_id, avatar_url, created_at, last_login_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (clean_email, clean_name, clean_provider, provider_user_id, avatar_url, now_str, now_str))
            user_id = cur.lastrowid

        cur.execute("SELECT * FROM users WHERE id = ?", (user_id,))
        updated_row = cur.fetchone()

    conn.close()
    return _format_user_dict(updated_row)


def register_email_user(
    email: str,
    name: str,
    password: str,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Register a new user with email and password."""
    clean_email = email.strip().lower()
    clean_name = name.strip() or clean_email.split("@")[0].title()

    if not clean_email or "@" not in clean_email:
        raise ValueError("Düzgün e-poçt ünvanı daxil edin.")
    if len(password) < 6:
        raise ValueError("Şifrə minimum 6 simvoldan ibarət olmalıdır.")

    conn = get_db_connection(db_path)
    try:
        with conn:
            cur = conn.cursor()
            cur.execute("SELECT id FROM users WHERE email = ?", (clean_email,))
            if cur.fetchone():
                raise ValueError("Bu e-poçt ünvanı ilə artıq qeydiyyatdan keçilib.")

            pwd_hash = hash_password(password)
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cur.execute("""
                INSERT INTO users (email, name, provider, password_hash, created_at, last_login_at)
                VALUES (?, ?, 'email', ?, ?, ?)
            """, (clean_email, clean_name, pwd_hash, now_str, now_str))
            user_id = cur.lastrowid

            cur.execute("SELECT * FROM users WHERE id = ?", (user_id,))
            user_row = cur.fetchone()
    finally:
        conn.close()
    return _format_user_dict(user_row)


def authenticate_email_user(
    email: str,
    password: str,
    db_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Authenticate a user with email and password. Returns user dict if successful."""
    clean_email = email.strip().lower()
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE email = ?", (clean_email,))
    user_row = cur.fetchone()

    if not user_row or not user_row["password_hash"]:
        conn.close()
        return None

    if not verify_password(password, user_row["password_hash"]):
        conn.close()
        return None

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with conn:
        conn.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (now_str, user_row["id"]))

    cur.execute("SELECT * FROM users WHERE id = ?", (user_row["id"],))
    updated_row = cur.fetchone()
    conn.close()
    return _format_user_dict(updated_row)


def update_user_name(user_id: int, new_name: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Update a user's display name."""
    clean_name = new_name.strip()
    if not clean_name:
        raise ValueError("Ad boş ola bilməz.")

    conn = get_db_connection(db_path)
    with conn:
        conn.execute("UPDATE users SET name = ? WHERE id = ?", (clean_name, user_id))
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE id = ?", (user_id,))
    row = cur.fetchone()
    conn.close()
    return _format_user_dict(row) if row else None


# ── Session Management ────────────────────────────────────────────────

def create_session(user_id: int, days_valid: int = 30, db_path: Optional[str] = None) -> str:
    """Create a new session token for user and store in sessions table."""
    token = secrets.token_urlsafe(36)
    expires_at = datetime.now() + timedelta(days=days_valid)
    expires_str = expires_at.strftime("%Y-%m-%d %H:%M:%S")

    conn = get_db_connection(db_path)
    with conn:
        conn.execute("""
            INSERT INTO sessions (token, user_id, expires_at)
            VALUES (?, ?, ?)
        """, (token, user_id, expires_str))
    conn.close()
    return token


def get_user_by_session(token: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Look up active user by session token. Returns None if session expired or missing."""
    if not token or not token.strip():
        return None

    conn = get_db_connection(db_path)
    cur = conn.cursor()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cur.execute("""
        SELECT u.*, s.expires_at as session_expires_at
        FROM sessions s
        JOIN users u ON s.user_id = u.id
        WHERE s.token = ? AND s.expires_at > ?
    """, (token.strip(), now_str))
    row = cur.fetchone()

    # Clean up expired sessions periodically
    if not row:
        with conn:
            conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now_str,))
        conn.close()
        return None

    conn.close()
    return _format_user_dict(row)


def delete_session(token: str, db_path: Optional[str] = None) -> bool:
    """Delete session token (log out)."""
    if not token:
        return False
    conn = get_db_connection(db_path)
    with conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM sessions WHERE token = ?", (token.strip(),))
        deleted = cur.rowcount > 0
    conn.close()
    return deleted


# ── Translation History per User ──────────────────────────────────────

def add_user_history_entry(
    user_id: int,
    filename: str,
    pages: int = 1,
    size_bytes: int = 0,
    download_url: str = "",
    preview_text: str = "",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Add a completed translation record to user's history."""
    conn = get_db_connection(db_path)
    with conn:
        cur = conn.cursor()
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cur.execute("""
            INSERT INTO user_history (user_id, filename, pages, size_bytes, download_url, preview_text, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (user_id, filename, pages, size_bytes, download_url, preview_text, now_str))
        hist_id = cur.lastrowid
        cur.execute("SELECT * FROM user_history WHERE id = ?", (hist_id,))
        row = cur.fetchone()
    conn.close()
    return dict(row)


def get_user_history(user_id: int, limit: int = 50, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Get history entries for user, latest first."""
    conn = get_db_connection(db_path)
    cur = conn.cursor()
    cur.execute("""
        SELECT * FROM user_history
        WHERE user_id = ?
        ORDER BY id DESC
        LIMIT ?
    """, (user_id, limit))
    rows = cur.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def clear_user_history(user_id: int, db_path: Optional[str] = None) -> bool:
    """Clear all history entries for user."""
    conn = get_db_connection(db_path)
    with conn:
        conn.execute("DELETE FROM user_history WHERE user_id = ?", (user_id,))
    conn.close()
    return True
