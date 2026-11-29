"""
Database layer for the Face Recognition Attendance System.

Uses PostgreSQL through the ``psycopg2`` adapter instead of SQLite.

Duplicate attendance prevention is enforced at two levels:

1. A UNIQUE constraint on (user_id, attendance_date, session_id), which is
   the real guarantee -- it holds even if two requests arrive simultaneously
   or the process restarts.
2. An explicit check in `record_attendance`, which lets the caller return a
   friendly message instead of raising a database error.

PostgreSQL connections are not safe to share cursors between threads. Flask
serves requests on multiple threads, so each thread gets its own connection
(thread-local).
"""

import os
import threading
from datetime import datetime

import psycopg2
from psycopg2.extras import RealDictCursor

import config

# Thread-local connections: each Flask request thread gets its own connection.
_local = threading.local()

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id       TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    email         TEXT,
    department    TEXT,
    face_encoding TEXT,
    sample_count  INTEGER DEFAULT 0,
    active        INTEGER DEFAULT 1,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS attendance (
    attendance_id  SERIAL PRIMARY KEY,
    user_id        TEXT NOT NULL,
    attendance_date TEXT NOT NULL,
    check_in_time  TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'Present',
    session_id     TEXT NOT NULL DEFAULT 'default',
    method         TEXT DEFAULT 'face',
    created_at     TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE,
    UNIQUE (user_id, attendance_date, session_id)
);

CREATE TABLE IF NOT EXISTS admin (
    username      TEXT PRIMARY KEY,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id    TEXT PRIMARY KEY,
    session_date  TEXT NOT NULL,
    start_time    TEXT NOT NULL,
    is_open       INTEGER DEFAULT 1,
    created_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(attendance_date);
CREATE INDEX IF NOT EXISTS idx_attendance_user ON attendance(user_id);
CREATE INDEX IF NOT EXISTS idx_users_name     ON users(name);
"""


# --------------------------------------------------------------------------
# Connection handling
# --------------------------------------------------------------------------
def get_connection():
    """Return a thread-local PostgreSQL connection, creating it if needed."""
    conn = getattr(_local, "conn", None)
    if conn is None or conn.closed:
        conn = psycopg2.connect(
            host=config.DB_HOST,
            port=config.DB_PORT,
            dbname=config.DB_NAME,
            user=config.DB_USER,
            password=config.DB_PASSWORD,
        )
        conn.autocommit = False
        _local.conn = conn
    return conn


def close_connection(_exc=None):
    conn = getattr(_local, "conn", None)
    if conn is not None:
        conn.close()
        _local.conn = None


def init_db():
    """Create tables if they do not exist and seed the default admin."""
    conn = get_connection()
    with conn.cursor() as cur:
        # psycopg2 allows multiple statements in a single execute().
        cur.execute(SCHEMA)
    conn.commit()
    _ensure_default_admin(conn)


def _cursor(conn):
    """Return a cursor that yields dict-like rows (like sqlite3.Row)."""
    return conn.cursor(cursor_factory=RealDictCursor)


def _ensure_default_admin(conn):
    cur = _cursor(conn)
    cur.execute(
        "SELECT username FROM admin WHERE username = %s",
        (config.ADMIN_USERNAME,),
    )
    row = cur.fetchone()
    if row is None:
        cur.execute(
            "INSERT INTO admin (username, password_hash, created_at) VALUES (%s, %s, %s)",
            (config.ADMIN_USERNAME, _hash_password(config.ADMIN_PASSWORD),
             _now_iso()),
        )
        conn.commit()


# --------------------------------------------------------------------------
# Password helpers (stdlib only -- hashlib + hmac)
# --------------------------------------------------------------------------
def _hash_password(password, salt=None):
    import hashlib
    import hmac

    if salt is None:
        salt = os.urandom(16).hex()
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100_000)
    return f"{salt}${digest.hex()}"


def verify_password(password, stored):
    import hmac

    try:
        salt, _ = stored.split("$", 1)
    except ValueError:
        return False
    return hmac.compare_digest(_hash_password(password, salt), stored)


def _now_iso():
    return datetime.now().isoformat(timespec="seconds")


# --------------------------------------------------------------------------
# Users
# --------------------------------------------------------------------------
def user_exists(user_id):
    cur = _cursor(get_connection())
    cur.execute(
        "SELECT 1 FROM users WHERE user_id = %s", (user_id,)
    )
    return cur.fetchone() is not None


def add_user(user_id, name, email=None, department=None, face_encoding=None,
             sample_count=0):
    conn = get_connection()
    cur = _cursor(conn)
    cur.execute(
        """INSERT INTO users
           (user_id, name, email, department, face_encoding, sample_count,
            active, created_at)
           VALUES (%s, %s, %s, %s, %s, %s, 1, %s)""",
        (user_id, name, email, department, face_encoding, sample_count,
         _now_iso()),
    )
    conn.commit()


def update_user(user_id, **fields):
    allowed = {"name", "email", "department", "face_encoding",
               "sample_count", "active"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return
    assignments = ", ".join(f"{key} = %s" for key in updates)
    conn = get_connection()
    cur = _cursor(conn)
    cur.execute(
        f"UPDATE users SET {assignments} WHERE user_id = %s",
        (*updates.values(), user_id),
    )
    conn.commit()


def delete_user(user_id):
    conn = get_connection()
    cur = _cursor(conn)
    cur.execute("DELETE FROM users WHERE user_id = %s", (user_id,))
    conn.commit()


def get_user(user_id):
    cur = _cursor(get_connection())
    cur.execute(
        "SELECT * FROM users WHERE user_id = %s", (user_id,)
    )
    return cur.fetchone()


def list_users(active_only=True, search=None):
    query = "SELECT * FROM users"
    clauses, params = [], []

    if active_only:
        clauses.append("active = 1")
    if search:
        clauses.append("(user_id ILIKE %s OR name ILIKE %s)")
        params.extend([f"%{search}%", f"%{search}%"])

    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY created_at DESC"

    cur = _cursor(get_connection())
    cur.execute(query, params)
    return cur.fetchall()


def count_users():
    conn = get_connection()
    cur = conn.cursor()  # scalar COUNT(*) returns a tuple
    cur.execute(
        "SELECT COUNT(*) FROM users WHERE active = 1"
    )
    return cur.fetchone()[0]


# --------------------------------------------------------------------------
# Attendance
# --------------------------------------------------------------------------
def attendance_exists(user_id, session_id, attendance_date=None):
    """True when this user already has a record for the date and session."""
    attendance_date = attendance_date or datetime.now().date().isoformat()
    cur = _cursor(get_connection())
    cur.execute(
        """SELECT 1 FROM attendance
           WHERE user_id = %s AND attendance_date = %s AND session_id = %s""",
        (user_id, attendance_date, session_id),
    )
    return cur.fetchone() is not None


def record_attendance(user_id, session_id="default", status="Present",
                      method="face", check_in_time=None):
    """
    Insert an attendance record.

    Returns (True, message) on success or (False, reason) when the person is
    already marked for that date and session. The UNIQUE constraint is the
    authoritative check; the SELECT merely produces a nicer message.
    """
    now = datetime.now()
    check_in_time = check_in_time or now.strftime("%H:%M:%S")
    attendance_date = now.date().isoformat()

    conn = get_connection()
    if attendance_exists(user_id, session_id, attendance_date):
        return False, "Already marked for this session"

    if get_user(user_id) is None:
        return False, "Unknown user"

    cur = _cursor(conn)
    try:
        cur.execute(
            """INSERT INTO attendance
               (user_id, attendance_date, check_in_time, status, session_id,
                method, created_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s)""",
            (user_id, attendance_date, check_in_time, status, session_id,
             method, _now_iso()),
        )
        conn.commit()
    except psycopg2.IntegrityError:
        # Another thread inserted the same record between our check and insert.
        conn.rollback()
        return False, "Already marked for this session"

    return True, f"Marked {status} at {check_in_time}"


def get_attendance(date=None, user_id=None, session_id=None, status=None,
                   limit=500):
    query = """SELECT a.*, u.name AS user_name
               FROM attendance a
               JOIN users u ON u.user_id = a.user_id
               WHERE 1 = 1"""
    clauses, params = [], []

    if date:
        clauses.append("a.attendance_date = %s")
        params.append(date)
    if user_id:
        clauses.append("a.user_id = %s")
        params.append(user_id)
    if session_id:
        clauses.append("a.session_id = %s")
        params.append(session_id)
    if status:
        clauses.append("a.status = %s")
        params.append(status)
    if date is None and user_id is None and session_id is None:
        clauses.append("a.attendance_date = %s")
        params.append(datetime.now().date().isoformat())

    if clauses:
        query += " AND " + " AND ".join(clauses)
    query += " ORDER BY a.attendance_date DESC, a.check_in_time DESC LIMIT %s"
    params.append(limit)

    cur = _cursor(get_connection())
    cur.execute(query, params)
    return cur.fetchall()


def get_all_attendance(limit=100000):
    cur = _cursor(get_connection())
    cur.execute(
        """SELECT a.*, u.name AS user_name
           FROM attendance a
           JOIN users u ON u.user_id = a.user_id
           ORDER BY a.attendance_date DESC, a.check_in_time DESC
           LIMIT %s""",
        (limit,),
    )
    return cur.fetchall()


def delete_attendance(attendance_id):
    conn = get_connection()
    cur = _cursor(conn)
    cur.execute("DELETE FROM attendance WHERE attendance_id = %s",
                (attendance_id,))
    conn.commit()


def clear_attendance(date=None, session_id=None):
    query = "DELETE FROM attendance WHERE 1 = 1"
    params = []
    if date:
        query += " AND attendance_date = %s"
        params.append(date)
    if session_id:
        query += " AND session_id = %s"
        params.append(session_id)
    conn = get_connection()
    cur = _cursor(conn)
    cur.execute(query, params)
    conn.commit()


# --------------------------------------------------------------------------
# Reporting / statistics
# --------------------------------------------------------------------------
def daily_summary(date=None):
    """
    Per-user presence for a date, including users who were absent.

    Exactly one row per user. A user can legitimately have several records on
    one date (one per session), so the join is aggregated rather than joined
    directly, otherwise the roster would repeat a user once per session.
    The bare status/session columns come from the row holding the earliest
    check-in, which is PostgreSQL's documented behaviour for DISTINCT ON.
    """
    date = date or datetime.now().date().isoformat()
    cur = _cursor(get_connection())
    cur.execute(
        """SELECT u.user_id, u.name, u.department,
                   (SELECT a.check_in_time
                    FROM attendance a
                    WHERE a.user_id = u.user_id AND a.attendance_date = %s
                    ORDER BY a.check_in_time ASC
                    LIMIT 1) AS check_in_time,
                   (SELECT a.status
                    FROM attendance a
                    WHERE a.user_id = u.user_id AND a.attendance_date = %s
                    ORDER BY a.check_in_time ASC
                    LIMIT 1) AS status,
                   (SELECT a.session_id
                    FROM attendance a
                    WHERE a.user_id = u.user_id AND a.attendance_date = %s
                    ORDER BY a.check_in_time ASC
                    LIMIT 1) AS session_id,
                   (SELECT COUNT(*)
                    FROM attendance a
                    WHERE a.user_id = u.user_id AND a.attendance_date = %s) AS session_count
            FROM users u
            WHERE u.active = 1
            ORDER BY u.name""",
        (date, date, date, date),
    )
    return cur.fetchall()


def statistics(date=None):
    date = date or datetime.now().date().isoformat()
    conn = get_connection()
    cur = conn.cursor()  # scalar COUNT(*) returns a tuple
    cur.execute(
        "SELECT COUNT(*) FROM users WHERE active = 1"
    )
    total_users = cur.fetchone()[0]

    cur.execute(
        "SELECT COUNT(*) FROM attendance WHERE attendance_date = %s", (date,)
    )
    marked = cur.fetchone()[0]

    cur.execute(
        "SELECT COUNT(*) FROM attendance WHERE attendance_date = %s AND status = %s",
        (date, "Late"),
    )
    late = cur.fetchone()[0]

    cur = _cursor(conn)
    cur.execute(
        """SELECT session_id, COUNT(*) AS total
           FROM attendance WHERE attendance_date = %s
           GROUP BY session_id""",
        (date,),
    )
    by_session = cur.fetchall()

    cur.execute(
        """SELECT a.*, u.name AS user_name
           FROM attendance a JOIN users u ON u.user_id = a.user_id
           ORDER BY a.created_at DESC LIMIT 10"""
    )
    recent = cur.fetchall()

    cur.execute(
        """SELECT attendance_date, COUNT(*) AS total
           FROM attendance
           GROUP BY attendance_date
           ORDER BY attendance_date DESC LIMIT 14"""
    )
    trend = cur.fetchall()

    return {
        "date": date,
        "total_users": total_users,
        "marked": marked,
        "late": late,
        "present": max(total_users - marked, 0),
        "attendance_rate": round(marked / total_users * 100, 1) if total_users else 0.0,
        "by_session": [dict(row) for row in by_session],
        "recent": [dict(row) for row in recent],
        "trend": [dict(row) for row in reversed(trend)],
    }


def attendance_by_user(start_date=None, end_date=None):
    query = """SELECT u.user_id, u.name, u.department,
                      COUNT(a.attendance_id) AS days_present
               FROM users u
               LEFT JOIN attendance a ON a.user_id = u.user_id"""
    params = []
    if start_date:
        query += " AND a.attendance_date >= %s"
        params.append(start_date)
    if end_date:
        query += " AND a.attendance_date <= %s"
        params.append(end_date)
    query += " WHERE u.active = 1 GROUP BY u.user_id ORDER BY days_present DESC"
    cur = _cursor(get_connection())
    cur.execute(query, params)
    return cur.fetchall()


# --------------------------------------------------------------------------
# Admin auth
# --------------------------------------------------------------------------
def authenticate(username, password):
    cur = _cursor(get_connection())
    cur.execute(
        "SELECT password_hash FROM admin WHERE username = %s", (username,)
    )
    row = cur.fetchone()
    if row is None:
        return False
    return verify_password(password, row["password_hash"])


def change_password(username, old_password, new_password):
    if not authenticate(username, old_password):
        return False, "Current password is incorrect"
    conn = get_connection()
    cur = _cursor(conn)
    cur.execute(
        "UPDATE admin SET password_hash = %s WHERE username = %s",
        (_hash_password(new_password), username),
    )
    conn.commit()
    return True, "Password updated"
