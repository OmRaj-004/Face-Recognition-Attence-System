"""
Face Recognition Attendance System -- Flask application.

Routes follow the structure suggested in the requirements document:

    /                 home page and live attendance scanner
    /login, /logout   admin authentication
    /register         register a new person and capture their face samples
    /video_feed       MJPEG stream of annotated webcam frames
    /mark_attendance  validate and record an attendance event
    /attendance       display attendance records
    /export           download CSV or Excel reports
    /dashboard        admin dashboard with statistics

Attendance is always written by `attendance.mark_attendance`, never by the
browser. The browser can request the status endpoint but cannot decide
whether someone's attendance is valid.
"""

import io
import os
from datetime import datetime, timedelta

from flask import (
    Flask, Response, abort, jsonify, redirect, render_template,
    request, session, send_file, url_for,
)

import attendance
import camera
import config
import database
import recognition

# --------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------
app = Flask(__name__, template_folder=config.TEMPLATE_DIR,
            static_folder=config.STATIC_DIR)
app.config.update(
    SECRET_KEY=config.SECRET_KEY,
    SESSION_COOKIE_HTTPONLY=config.SESSION_COOKIE_HTTPONLY,
    SESSION_COOKIE_SAMESITE=config.SESSION_COOKIE_SAMESITE,
    MAX_CONTENT_LENGTH=16 * 1024 * 1024,
)
app.teardown_appcontext(database.close_connection)


# --------------------------------------------------------------------------
# Shared singletons
# --------------------------------------------------------------------------
def get_engine():
    """Return the process-wide FaceEngine, creating it on first use."""
    if "engine" not in app.extensions:
        try:
            app.extensions["engine"] = recognition.FaceEngine()
        except recognition.RecognitionError as error:
            print(f"[app] engine unavailable: {error}")
            app.extensions["engine"] = None
    return app.extensions["engine"]


def _on_recognized(user_id, result):
    """
    Callback invoked by the camera thread when a face is confidently matched.

    This is the automatic attendance path. The browser plays no part in it.
    """
    manager = camera.CameraManager.instance()
    outcome = attendance.mark_attendance(
        user_id, session_id=manager.session_id, method="face"
    )
    if outcome.success:
        print(f"[app] attendance recorded: {outcome.record}")
    return outcome.message


def get_camera():
    """Return the shared camera manager, starting the camera if needed."""
    engine = get_engine()
    if engine is not None:
        engine.reload_users()

    manager = camera.CameraManager.instance(
        engine=engine,
        tracker=attendance.PresenceTracker(),
        on_recognition=_on_recognized,
        session_id=session.get("session_id") or config.DEFAULT_SESSION_ID,
    )
    if not manager.camera.is_running and not manager.camera.error:
        manager.start()
    return manager


@app.context_processor
def inject_globals():
    """Values every template needs, without repeating this per view."""
    return {
        "now": datetime.now(),
        "sessions": config.CONFIGURED_SESSIONS,
        "default_session": session.get("session_id") or config.DEFAULT_SESSION_ID,
        "backend": (get_engine().backend.name if get_engine() else "unavailable"),
        "detector": (get_engine().detector.name if get_engine() else "unavailable"),
    }


# --------------------------------------------------------------------------
# Auth helpers
# --------------------------------------------------------------------------
def login_required(view):
    """Redirect to the login page when the admin session is missing."""
    from functools import wraps

    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("admin"):
            if request.path.startswith("/api/"):
                return jsonify({"error": "authentication required"}), 401
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)

    return wrapped


@app.context_processor
def inject_admin():
    return {"current_user": session.get("admin")}


# --------------------------------------------------------------------------
# Auth routes
# --------------------------------------------------------------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    error = None

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if database.authenticate(username, password):
            session["admin"] = username
            session["session_id"] = request.form.get("session_id") \
                or config.DEFAULT_SESSION_ID
            return redirect(request.args.get("next") or url_for("index"))
        error = "Incorrect username or password"

    return render_template("login.html", error=error), \
        (401 if error else 200)


@app.route("/logout")
def logout():
    session.clear()
    manager = camera.CameraManager._instance
    if manager is not None:
        manager.camera.session_id = config.DEFAULT_SESSION_ID
    return redirect(url_for("login"))


# --------------------------------------------------------------------------
# Home / live scanner
# --------------------------------------------------------------------------
@app.route("/")
def index():
    records = database.get_attendance(limit=15)
    return render_template("index.html", records=records)


@app.route("/video_feed")
@login_required
def video_feed():
    """MJPEG stream of the annotated webcam feed."""
    manager = get_camera()
    if manager.camera.error:
        abort(503, description=manager.camera.error)

    return Response(
        manager.camera.generate(),
        mimetype=f"multipart/x-mixed-replace; boundary={camera.BOUNDARY}",
        headers={"Cache-Control": "no-cache", "Pragma": "no-cache",
                 "X-Accel-Buffering": "no"},
    )


@app.route("/camera/start", methods=["POST"])
@login_required
def camera_start():
    manager = get_camera()
    return jsonify({"ok": not manager.camera.error,
                    "error": manager.camera.error, **manager.status})


@app.route("/camera/stop", methods=["POST"])
@login_required
def camera_stop():
    manager = camera.CameraManager._instance
    if manager is not None:
        manager.stop()
    return jsonify({"ok": True})


# --------------------------------------------------------------------------
# Registration
# --------------------------------------------------------------------------
@app.route("/register", methods=["GET", "POST"])
@login_required
def register():
    error, success = None, None
    values = {"user_id": "", "name": "", "email": "", "department": ""}

    if request.method == "POST":
        values = {
            "user_id": request.form.get("user_id", "").strip(),
            "name": request.form.get("name", "").strip(),
            "email": request.form.get("email", "").strip() or None,
            "department": request.form.get("department", "").strip() or None,
        }
        count = int(request.form.get("sample_count", 0) or 0)

        if not values["user_id"] or not values["name"]:
            error = "User ID and name are both required."
        elif database.user_exists(values["user_id"]):
            error = f"User ID '{values['user_id']}' is already registered."
        elif count < config.MIN_REGISTRATION_SAMPLES:
            error = (f"Capture at least {config.MIN_REGISTRATION_SAMPLES} "
                     f"samples (you captured {count}).")
        else:
            engine = get_engine()
            folder = engine.dataset_path(values["user_id"])
            samples = len([f for f in os.listdir(folder)
                           if f.lower().endswith((".jpg", ".jpeg", ".png"))]) \
                if os.path.isdir(folder) else 0

            database.add_user(
                values["user_id"], values["name"], values["email"],
                values["department"], sample_count=samples,
            )
            engine.reload_users()
            engine.train()
            success = (f"Registered {values['name']} with {samples} sample(s). "
                       "The model has been retrained.")
            values = {"user_id": "", "name": "", "email": "", "department": ""}

    return render_template(
        "register.html", error=error, success=success, values=values,
        required_samples=config.MIN_REGISTRATION_SAMPLES,
        target_samples=config.REGISTRATION_SAMPLES,
    )


@app.route("/register/capture", methods=["POST"])
@login_required
def register_capture():
    """
    Save one captured frame as a training sample.

    Accepts a multipart image upload. The sample is only stored when a face
    is actually detected, which keeps unusable frames out of the dataset.

    Every code path returns JSON so the browser's fetch() caller never
    receives an HTML error page (which would break res.json()).
    """
    engine = get_engine()
    if engine is None:
        return jsonify({"ok": False,
                        "error": "Recognition engine is unavailable"}), 503

    user_id = (request.form.get("user_id") or "").strip()

    if not user_id:
        return jsonify({"ok": False, "error": "user_id is required"}), 400
    if database.user_exists(user_id):
        return jsonify({"ok": False,
                        "error": "User already exists - cancel and restart"}), 400

    upload = request.files.get("image")
    if upload is None:
        return jsonify({"ok": False, "error": "No image received"}), 400

    import cv2
    import numpy as np

    raw = np.frombuffer(upload.read(), dtype=np.uint8)
    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"ok": False, "error": "Could not decode the image"}), 400

    try:
        faces, _ = engine.detect(frame)
    except recognition.RecognitionError as error:
        return jsonify({"ok": False, "error": str(error)}), 503
    except Exception as error:  # any other detection error -> JSON, not HTML
        return jsonify({"ok": False, "error": f"Detection failed: {error}"}), 503

    if not faces:
        return jsonify({
            "ok": False,
            "error": "No face detected. Face the camera in even lighting.",
        }), 400

    # Keep the largest face, which is almost always the intended subject.
    largest = max(faces, key=lambda f: f[2] * f[3])

    # Shared with the live recognition path so training samples and inference
    # frames are framed identically.
    crop = recognition.crop_face_region(frame, largest)
    if crop is None:
        return jsonify({"ok": False, "error": "Face box is out of frame"}), 400

    try:
        _, count = engine.add_sample(user_id, crop)
    except Exception as error:
        return jsonify({"ok": False,
                        "error": f"Failed to save sample: {error}"}), 500

    return jsonify({"ok": True, "count": count,
                    "required": config.MIN_REGISTRATION_SAMPLES})


@app.route("/register/cancel", methods=["POST"])
@login_required
def register_cancel():
    """Discard samples captured for an unfinished registration."""
    engine = get_engine()
    user_id = (request.form.get("user_id") or "").strip()
    if user_id and not database.user_exists(user_id):
        if engine is not None:
            engine.remove_samples(user_id)
        return jsonify({"ok": True})
    return jsonify({"ok": False, "error": "User is already registered"}), 400


# --------------------------------------------------------------------------
# Attendance marking
# --------------------------------------------------------------------------
@app.route("/mark_attendance", methods=["POST"])
@login_required
def mark_attendance():
    """
    Record attendance for a recognised user.

    This is the fallback/manual path used by the API and the dashboard. The
    webcam loop calls attendance.mark_attendance directly in-process; it
    does not POST here for every frame.
    """
    payload = request.get_json(silent=True) or request.form
    user_id = (payload.get("user_id") or "").strip()
    session_id = (payload.get("session_id")
                  or session.get("session_id")
                  or config.DEFAULT_SESSION_ID)

    if not user_id:
        return jsonify({"ok": False, "error": "user_id is required"}), 400

    result = attendance.mark_attendance(user_id, session_id=session_id,
                                        method="manual")
    return jsonify({
        "ok": result.success,
        "message": result.message,
        "reason": result.reason,
        "record": result.record,
    }), (200 if result.success else 409)


@app.route("/api/status")
@login_required
def api_status():
    """Live status polled by the scanner page."""
    manager = camera.CameraManager._instance
    stats = database.statistics()
    return jsonify({
        "camera": manager.status if manager else {"running": False},
        "registered_users": database.count_users(),
        "marked_today": stats["marked"],
        "attendance_rate": stats["attendance_rate"],
        "trained": get_engine().is_trained if get_engine() else False,
    })


# --------------------------------------------------------------------------
# Users
# --------------------------------------------------------------------------
@app.route("/users")
@login_required
def users():
    search = request.args.get("q", "").strip()
    rows = database.list_users(active_only=False, search=search or None)
    return render_template("users.html", users=rows, search=search)


@app.route("/users/<user_id>/delete", methods=["POST"])
@login_required
def delete_user(user_id):
    engine = get_engine()
    database.delete_user(user_id)
    if engine is not None:
        engine.remove_samples(user_id)
        engine.reload_users()
        engine.train()
    flash_like = f"Deleted {user_id}"
    if request.headers.get("X-Requested-With") == "fetch":
        return jsonify({"ok": True, "message": flash_like})
    return redirect(url_for("users"))


@app.route("/users/<user_id>/toggle", methods=["POST"])
@login_required
def toggle_user(user_id):
    user = database.get_user(user_id)
    if user is None:
        abort(404)
    database.update_user(user_id, active=0 if user["active"] else 1)
    engine = get_engine()
    if engine is not None:
        engine.reload_users()
        engine.train()
    return redirect(url_for("users"))


# --------------------------------------------------------------------------
# Attendance records and reports
# --------------------------------------------------------------------------
@app.route("/attendance")
@login_required
def attendance_records():
    date = request.args.get("date") or datetime.now().date().isoformat()
    session_id = request.args.get("session") or None
    user_id = request.args.get("user_id") or None
    status = request.args.get("status") or None

    records = database.get_attendance(date=date, session_id=session_id,
                                     user_id=user_id, status=status)
    summary = database.daily_summary(date)
    stats = database.statistics(date)

    return render_template(
        "attendance.html", records=records, summary=summary, stats=stats,
        date=date, session_id=session_id or "", user_id=user_id or "",
        status=status or "",
    )


@app.route("/attendance/<int:attendance_id>/delete", methods=["POST"])
@login_required
def delete_attendance(attendance_id):
    database.delete_attendance(attendance_id)
    return redirect(url_for("attendance_records", date=request.args.get("date")))


@app.route("/dashboard")
@login_required
def dashboard():
    date = request.args.get("date") or datetime.now().date().isoformat()
    return render_template("dashboard.html",
                           stats=database.statistics(date),
                           summary=database.daily_summary(date),
                           by_user=database.attendance_by_user(),
                           date=date)


@app.route("/export")
@login_required
def export():
    """
    Download attendance as CSV or Excel.

    With no filters this exports every record; otherwise it honours the
    same date/session/status filters as the attendance page.
    """
    fmt = (request.args.get("format") or "csv").lower()
    filtered = any(request.args.get(key) for key in ("date", "session",
                                                     "status", "user_id"))

    if filtered:
        rows = database.get_attendance(
            date=request.args.get("date"),
            session_id=request.args.get("session"),
            user_id=request.args.get("user_id"),
            status=request.args.get("status"),
            limit=100000,
        )
    else:
        rows = database.get_all_attendance()

    records = [dict(row) for row in rows]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    if fmt == "xlsx":
        return _export_excel(records, stamp)
    return _export_csv(records, stamp)


def _to_frame(records):
    import pandas as pd

    columns = ["attendance_id", "user_id", "user_name", "attendance_date",
               "check_in_time", "status", "session_id", "method", "created_at"]
    frame = pd.DataFrame(records)
    if frame.empty:
        frame = pd.DataFrame(columns=columns)
    else:
        for column in columns:
            if column not in frame.columns:
                frame[column] = None
        frame = frame[columns]
    return frame


def _export_csv(records, stamp):
    import pandas as pd

    buffer = io.StringIO()
    _to_frame(records).to_csv(buffer, index=False)
    return Response(
        buffer.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition":
                 f'attachment; filename="attendance-{stamp}.csv"'},
    )


def _export_excel(records, stamp):
    import pandas as pd

    frame = _to_frame(records)

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False, sheet_name="Attendance")
    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name=f"attendance-{stamp}.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument."
                 "spreadsheetml.sheet",
    )


# --------------------------------------------------------------------------
# Training and maintenance
# --------------------------------------------------------------------------
@app.route("/train", methods=["POST"])
@login_required
def train():
    engine = get_engine()
    if engine is None:
        return jsonify({"ok": False,
                        "error": "Recognition engine is unavailable"}), 503
    engine.reload_users()
    count = engine.train()
    return jsonify({"ok": True, "samples": count,
                    "users": engine.registered_count,
                    "trained": engine.is_trained})


@app.route("/session/set", methods=["POST"])
@login_required
def set_session():
    payload = request.get_json(silent=True, force=True)
    if not isinstance(payload, dict):
        payload = {}
    raw_session = (request.form.get("session_id")
                   or payload.get("session_id")
                   or config.DEFAULT_SESSION_ID)
    session_id = str(raw_session).strip() or config.DEFAULT_SESSION_ID
    session["session_id"] = session_id
    manager = camera.CameraManager._instance
    if manager is not None:
        manager.session_id = session_id
        manager.camera.session_id = session_id
    if request.headers.get("X-Requested-With") == "fetch":
        return jsonify({"ok": True, "session_id": session_id})
    return redirect(request.referrer or url_for("index"))


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------
@app.errorhandler(404)
def not_found(_error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "not found"}), 404
    return render_template("error.html", code=404,
                           message="Page not found"), 404


@app.errorhandler(500)
def server_error(_error):
    return render_template("error.html", code=500,
                           message="Something went wrong"), 500


# --------------------------------------------------------------------------
# Startup
# --------------------------------------------------------------------------
def bootstrap():
    """Prepare the database and recognition engine before serving requests."""
    database.init_db()
    print("[app] database ready")

    engine = get_engine()
    if engine is None:
        print("[app] recognition engine unavailable - registration disabled")
        return

    print(f"[app] detector: {engine.detector.name} | "
          f"recognition: {engine.backend.name} | "
          f"threshold: {engine.threshold}")

    if engine.registered_count and not engine.is_trained:
        print("[app] no trained model found - training from dataset/")
        engine.train()

    if engine.is_trained:
        print(f"[app] model ready for {engine.registered_count} user(s)")


if __name__ == "__main__":
    bootstrap()
    print(f"\n  Face Recognition Attendance System")
    print(f"  Open http://{config.HOST}:{config.PORT} in your browser\n")
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG,
            threaded=True)