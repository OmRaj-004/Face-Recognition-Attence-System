"""
Attendance service.

All attendance decisions live here rather than in route handlers or in the
browser. The webcam loop and the HTTP routes both call `mark_attendance`,
so validation rules (duplicate prevention, late calculation, attendance
window) are applied identically no matter how attendance was triggered.
"""

import threading
import time
from datetime import datetime, date as date_cls

import config
import database


class AttendanceResult:
    """Small result object so callers can react without parsing strings."""

    def __init__(self, success, message, record=None, reason=None):
        self.success = success
        self.message = message
        self.record = record
        self.reason = reason

    def __bool__(self):
        return self.success


def _parse_hhmm(value):
    try:
        return datetime.strptime(value, "%H:%M").time()
    except (TypeError, ValueError):
        return None


def within_attendance_window(now=None):
    """
    Check whether attendance can currently be marked.

    Returns (allowed, message). When no window is configured this always
    allows marking, so the feature is opt-in.
    """
    now = now or datetime.now()
    start = _parse_hhmm(config.ATTENDANCE_WINDOW_START)
    end = _parse_hhmm(config.ATTENDANCE_WINDOW_END)

    if start is None or end is None:
        return True, "No attendance window configured"

    current = now.time()
    if start <= end:
        allowed = start <= current <= end
    else:
        # Window wraps past midnight, e.g. 22:00 -> 02:00
        allowed = current >= start or current <= end

    window = f"{config.ATTENDANCE_WINDOW_START} - {config.ATTENDANCE_WINDOW_END}"
    if allowed:
        return True, f"Within attendance window {window}"
    return False, f"Outside attendance window {window}"


def calculate_status(now=None):
    """Return 'Late' when the session start plus grace period has passed."""
    now = now or datetime.now()
    start = _parse_hhmm(config.SESSION_START_TIME)
    if start is None:
        return "Present"

    grace_end = datetime.combine(now.date(), start)
    grace_end += __import__("datetime").timedelta(
        minutes=config.LATE_GRACE_MINUTES
    )
    return "Late" if now > grace_end else "Present"


def mark_attendance(user_id, session_id=None, method="face", now=None,
                    check_window=True):
    """
    Record attendance for a user. This is the single entry point used by the
    webcam loop, the API and any manual marking from the dashboard.

    Returns an AttendanceResult.
    """
    now = now or datetime.now()
    session_id = session_id or config.DEFAULT_SESSION_ID

    user = database.get_user(user_id)
    if user is None:
        return AttendanceResult(False, f"User '{user_id}' is not registered",
                                reason="unknown_user")

    if not user["active"]:
        return AttendanceResult(False, f"User '{user_id}' is inactive",
                                reason="inactive_user")

    if check_window:
        allowed, message = within_attendance_window(now)
        if not allowed:
            return AttendanceResult(False, message, reason="outside_window")

    if database.attendance_exists(user_id, session_id, now.date().isoformat()):
        return AttendanceResult(
            False,
            f"{user['name']} is already marked for session '{session_id}'",
            reason="duplicate",
        )

    status = calculate_status(now)
    success, message = database.record_attendance(
        user_id=user_id,
        session_id=session_id,
        status=status,
        method=method,
        check_in_time=now.strftime("%H:%M:%S"),
    )

    if not success:
        return AttendanceResult(False, message, reason="duplicate")

    record = {
        "user_id": user_id,
        "name": user["name"],
        "attendance_date": now.date().isoformat(),
        "check_in_time": now.strftime("%H:%M:%S"),
        "status": status,
        "session_id": session_id,
    }
    return AttendanceResult(True, message, record=record)


# --------------------------------------------------------------------------
# Presence debouncing
# --------------------------------------------------------------------------
class PresenceTracker:
    """
    Requires a face to be recognized consistently for several consecutive
    frames before attendance is recorded. A single frame match is too weak
    evidence to log someone's attendance.

    Also holds a short cooldown so a person standing in front of the camera
    does not spam the service with repeated lookups.
    """

    def __init__(self, required_frames=config.CONFIDENCE_FRAMES,
                 hold_seconds=config.PRESENCE_HOLD_SECONDS):
        self.required_frames = required_frames
        self.hold_seconds = hold_seconds
        self._streaks = {}      # user_id -> consecutive frame count
        self._last_seen = {}    # user_id -> monotonic timestamp
        self._lock = threading.Lock()

    def observe(self, user_id):
        """
        Feed a recognition result in.

        Returns True only on the frame where the person crosses the
        confidence threshold, so the caller records attendance exactly once.
        """
        if user_id is None:
            return False

        now = time.monotonic()
        with self._lock:
            last = self._last_seen.get(user_id)
            if last is not None and (now - last) < self.hold_seconds:
                return False

            count = self._streaks.get(user_id, 0) + 1
            self._streaks[user_id] = count

            if count >= self.required_frames:
                self._streaks[user_id] = 0
                self._last_seen[user_id] = now
                return True

        return False

    def reset(self):
        with self._lock:
            self._streaks.clear()
            self._last_seen.clear()