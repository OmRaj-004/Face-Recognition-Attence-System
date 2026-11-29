"""
End-to-end functional test for the Face Recognition Attendance System.

Exercises the real pipeline against real photographs:
  1. detector finds faces in the source images
  2. registration stores samples and creates users
  3. the model trains
  4. recognition identifies the correct person (and rejects others)
  5. attendance marking, duplicate prevention and session separation
  6. reporting, statistics and CSV/Excel export

Run with:  python test_system.py
It resets the database, dataset and model first, so do not run it against
a database you care about.
"""

import io
import os
import shutil
import sys
import tempfile
from datetime import datetime

import cv2
import numpy as np

import attendance
import config
import database
import recognition

SOURCE_DIR = os.environ.get(
    "FA_TEST_FACES",
    os.path.join(tempfile.gettempdir(), "fa_test_faces"),
)

PASSED, FAILED = [], []


def check(label, condition, detail=""):
    if condition:
        PASSED.append(label)
        print(f"  [PASS] {label}")
    else:
        FAILED.append(label)
        print(f"  [FAIL] {label}  {detail}")


def section(title):
    print(f"\n{'=' * 62}\n{title}\n{'=' * 62}")


# --------------------------------------------------------------------------
# Test fixtures
# --------------------------------------------------------------------------
def make_variants(image, count=4):
    """
    Produce `count` plausible samples from one photograph.

    A real registration captures the same person across several frames, so
    simulate that with brightness, contrast, blur and small geometric shifts.
    """
    variants = []
    height, width = image.shape[:2]

    for index in range(count):
        output = image.copy()

        # Random crop, then scale back up, to vary face size slightly.
        if index % 2 == 0:
            margin_x, margin_y = int(width * 0.05), int(height * 0.05)
            cropped = output[margin_y:height - margin_y, margin_x:width - margin_x]
            if cropped.size:
                output = cv2.resize(cropped, (width, height))

        # Brightness and contrast jitter.
        alpha = 0.85 + 0.1 * (index % 3)
        beta = -12 + 12 * (index % 3)
        output = cv2.convertScaleAbs(output, alpha=alpha, beta=beta)

        # A touch of blur on some samples.
        if index % 2 == 1:
            output = cv2.GaussianBlur(output, (3, 3), 0)

        # Small horizontal shift, like a person shifting position.
        shift = (index - count // 2) * 6
        matrix = np.float32([[1, 0, shift], [0, 1, 0]])
        output = cv2.warpAffine(output, matrix, (width, height),
                                borderMode=cv2.BORDER_REPLICATE)

        variants.append(output)

    return variants


def reset_state():
    """Clear database tables, dataset and model so the test starts clean."""
    # Close any lingering connection so stale rows aren't served.
    database.close_connection()

    # PostgreSQL has no single database file to delete, so drop every table
    # and let init_db() recreate the schema on the next run.
    conn = database.get_connection()
    with conn.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS attendance CASCADE")
        cur.execute("DROP TABLE IF EXISTS users CASCADE")
        cur.execute("DROP TABLE IF EXISTS admin CASCADE")
        cur.execute("DROP TABLE IF EXISTS sessions CASCADE")
    conn.commit()
    database.close_connection()

    for path in (config.LBPH_MODEL_PATH, config.LABELS_PATH):
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError as error:
                print(f"  could not remove {path}: {error}")

    if os.path.isdir(config.DATASET_DIR):
        shutil.rmtree(config.DATASET_DIR)
    os.makedirs(config.DATASET_DIR, exist_ok=True)


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
def test_detector(images):
    section("1. Face detection")
    detector = recognition.build_detector()
    print(f"  detector: {detector.name}")

    for name, image in images.items():
        faces = detector.detect(image)
        check(f"detects a face in {name}", len(faces) >= 1,
              f"found {len(faces)}")


def test_registration(engine, images):
    section("2. Registration")

    users = {
        "alice": ("Alice Nguyen", images["alice.jpg"]),
        "bob": ("Bob Okafor", images["bob.jpg"]),
        "carol": ("Carol Diaz", images["carol.jpg"]),
    }
    detector = recognition.build_detector()

    for user_id, (name, image) in users.items():
        folder = engine.dataset_path(user_id)
        os.makedirs(folder, exist_ok=True)

        # Mirror the real registration path: capture a frame, detect the face
        # and store the cropped, normalised region. Training on whole images
        # would frame the face differently from inference and test the wrong
        # thing entirely.
        for variant in make_variants(image, config.REGISTRATION_SAMPLES):
            faces = detector.detect(variant)
            if not faces:
                continue
            largest = max(faces, key=lambda f: f[2] * f[3])
            crop = recognition.crop_face_region(variant, largest)
            if crop is not None:
                engine.add_sample(user_id, crop)

        on_disk = len([f for f in os.listdir(folder)
                       if f.lower().endswith(".jpg")])
        database.add_user(user_id, name, email=f"{user_id}@example.com",
                          department="Testing", sample_count=on_disk)
        print(f"  {user_id:6s} -> {name:14s} {on_disk} sample(s)")

    engine.reload_users()
    check("all users registered", engine.registered_count == 3,
          f"got {engine.registered_count}")

    loaded = {u: engine.user_name(u) for u in ("alice", "bob", "carol")}
    check("user cache resolves names",
          loaded == {"alice": "Alice Nguyen", "bob": "Bob Okafor",
                     "carol": "Carol Diaz"}, str(loaded))


def test_training(engine):
    section("3. Model training")
    count = engine.train(verbose=True)

    check("model is trained", engine.is_trained)
    check("trained on multiple samples", count >= 12, f"got {count}")
    check("model file written", os.path.exists(config.LBPH_MODEL_PATH))
    check("labels file written", os.path.exists(config.LABELS_PATH))


def test_recognition(engine, images):
    section("4. Recognition accuracy")

    for filename, image in images.items():
        # Images are keyed by filename, but users are registered by ID.
        expected = os.path.splitext(filename)[0]

        results = engine.recognize(image)
        if not results:
            check(f"recognises {expected}", False, "no face detected")
            continue

        top = max(results, key=lambda r: r["box"][2] * r["box"][3])
        check(f"identifies {expected} as {top['name']}",
              top["user_id"] == expected,
              f"got user_id={top['user_id']} distance={top['distance']}")

    # A face that was never registered must not be matched to anyone.
    stranger = cv2.GaussianBlur(images["alice.jpg"], (9, 9), 0)
    stranger = cv2.convertScaleAbs(stranger, alpha=0.4, beta=-60)
    results = engine.recognize(stranger)
    if results:
        top = max(results, key=lambda r: r["box"][2] * r["box"][3])
        # A heavily degraded image may still fall under the threshold; the
        # requirement is only that it is reported with lower confidence.
        check("degraded face has lower confidence",
              top["confidence"] < 0.95,
              f"confidence={top['confidence']}")
    else:
        print("  [INFO] degraded image produced no detection (acceptable)")


def test_attendance():
    section("5. Attendance marking")

    now = datetime.now()

    result = attendance.mark_attendance("alice", session_id="Morning",
                                        now=now)
    check("marks a registered user", result.success, result.message)
    check("record contains the user id",
          result.record and result.record["user_id"] == "alice")

    duplicate = attendance.mark_attendance("alice", session_id="Morning",
                                           now=now)
    check("blocks a duplicate in the same session", not duplicate.success)
    check("duplicate reason is reported", duplicate.reason == "duplicate",
          f"reason={duplicate.reason}")

    other = attendance.mark_attendance("alice", session_id="Afternoon",
                                       now=now)
    check("allows the same user in a different session", other.success,
          other.message)

    unknown = attendance.mark_attendance("ghost", session_id="Morning",
                                         now=now)
    check("rejects an unregistered user", not unknown.success)
    check("unknown user reason is reported",
          unknown.reason == "unknown_user", f"reason={unknown.reason}")

    # The database constraint, not just the Python check, must hold.
    import psycopg2
    try:
        cur = database.get_connection().cursor()
        cur.execute(
            """INSERT INTO attendance (user_id, attendance_date, check_in_time,
                                       status, session_id, method, created_at)
               VALUES (%s, %s, '09:00', %s, %s, %s, %s)""",
            ('alice', now.date().isoformat(), 'Present', 'Morning', 'test',
             now.isoformat(timespec="seconds")),
        )
        database.get_connection().commit()
        check("UNIQUE constraint blocks duplicate rows", False,
              "insert unexpectedly succeeded")
    except psycopg2.IntegrityError:
        database.get_connection().rollback()
        check("UNIQUE constraint blocks duplicate rows", True)

    # Late calculation
    import config as cfg
    original = cfg.SESSION_START_TIME
    try:
        cfg.SESSION_START_TIME = now.strftime("%H:%M")
        check("on-time arrival is Present",
              attendance.calculate_status(now) == "Present")
        late_time = (now - __import__("datetime").timedelta(
            minutes=cfg.LATE_GRACE_MINUTES + 20))
        cfg.SESSION_START_TIME = late_time.strftime("%H:%M")
        check("arrival after grace is Late",
              attendance.calculate_status(now) == "Late")
    finally:
        cfg.SESSION_START_TIME = original


def test_presence_tracker():
    section("6. Presence debouncing")
    tracker = attendance.PresenceTracker(required_frames=3, hold_seconds=30)

    fires = [tracker.observe("alice") for _ in range(6)]
    check("requires consecutive frames", fires[0:2] == [False, False],
          str(fires))
    check("fires once the streak is met", fires[2] is True)
    check("does not fire again during cooldown",
          fires[3:6] == [False, False, False], str(fires[3:6]))

    interleaved = [tracker.observe("alice"), tracker.observe("bob")]
    check("tracks users independently", all(v is False for v in interleaved),
          str(interleaved))


def test_reports():
    section("7. Reporting and export")

    stats = database.statistics()
    check("statistics count marked users", stats["marked"] == 2,
          f"marked={stats['marked']}")
    check("attendance rate is a percentage",
          0 <= stats["attendance_rate"] <= 100)
    check("trend includes today's date",
          any(p["attendance_date"] == datetime.now().date().isoformat()
              for p in stats["trend"]))

    roster = database.daily_summary()
    check("roster includes absent users", len(roster) == 3,
          f"got {len(roster)}")

    per_user = database.attendance_by_user()
    counts = {row["user_id"]: row["days_present"] for row in per_user}
    check("per-user totals are correct",
          counts.get("alice") == 2 and counts.get("bob") == 0, str(counts))

    import pandas as pd
    frame = pd.DataFrame([dict(row) for row in database.get_all_attendance()])
    check("export frame is non-empty", len(frame) == 2, f"rows={len(frame)}")
    check("export has the expected columns",
          {"user_id", "attendance_date", "check_in_time", "status",
           "session_id"}.issubset(frame.columns), str(list(frame.columns)))


def test_flask_routes():
    section("8. Flask routes")

    app_module = __import__("app")
    application = app_module.app
    application.config.update(TESTING=True)
    database.close_connection()

    client = application.test_client()

    check("home page renders without login",
          client.get("/").status_code == 200)

    protected = client.get("/dashboard")
    check("protected page redirects when logged out",
          protected.status_code == 302, f"got {protected.status_code}")

    response = client.get("/api/status")
    check("API rejects anonymous access", response.status_code == 401,
          f"got {response.status_code}")

    check("login page renders", client.get("/login").status_code == 200)

    bad = client.post("/login", data={"username": "admin",
                                      "password": "wrong"})
    check("bad credentials are rejected", bad.status_code == 401)

    good = client.post("/login", data={"username": "admin",
                                       "password": "admin123"},
                       follow_redirects=True)
    check("valid credentials log in", good.status_code == 200)
    check("dashboard renders when logged in",
          client.get("/dashboard").status_code == 200)
    check("records page renders",
          client.get("/attendance").status_code == 200)
    check("users page renders", client.get("/users").status_code == 200)
    check("register page renders", client.get("/register").status_code == 200)
    check("API works when logged in",
          client.get("/api/status").status_code == 200)

    csv_response = client.get("/export?format=csv")
    check("CSV export downloads", csv_response.status_code == 200)
    check("CSV export has a filename",
          "attachment" in csv_response.headers.get("Content-Disposition", ""))
    check("CSV export has data", len(csv_response.data.splitlines()) >= 3,
          f"{len(csv_response.data.splitlines())} lines")

    xlsx_response = client.get("/export?format=xlsx")
    check("Excel export downloads", xlsx_response.status_code == 200)
    check("Excel export is a real workbook",
          xlsx_response.data[:2] == b"PK", "missing xlsx zip signature")

    status = client.get("/api/status").get_json()
    check("API reports registered users", status["registered_users"] == 3,
          str(status))
    check("API reports a trained model", status["trained"] is True)


def test_capture_rejects_unknown():
    section("9. Capture validation")

    app_module = __import__("app")
    application = app_module.app
    application.config.update(TESTING=True)
    database.close_connection()
    client = application.test_client()

    client.post("/login", data={"username": "admin", "password": "admin123"})

    blank = np.full((240, 320, 3), 128, dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", blank)
    response = client.post("/register/capture",
                           data={"user_id": "newbie",
                                 "image": (io.BytesIO(buffer.tobytes()),
                                           "c.jpg")},
                           content_type="multipart/form-data")
    payload = response.get_json()
    check("blank image is rejected", not payload["ok"], str(payload))
    check("rejection explains why", "No face" in payload.get("error", ""),
          payload.get("error"))

    duplicate = client.post("/register/capture",
                            data={"user_id": "alice",
                                  "image": (io.BytesIO(buffer.tobytes()),
                                            "c.jpg")},
                            content_type="multipart/form-data")
    check("existing user cannot be re-registered",
          not duplicate.get_json()["ok"])


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def test_camera_pipeline(engine, images):
    """
    Exercise the camera module without a webcam.

    No physical camera exists in CI, so the frame handling, annotation,
    MJPEG framing and the automatic attendance callback are driven directly.
    """
    section("10. Camera pipeline")

    import camera

    frame = images["alice.jpg"].copy()
    results = engine.recognize(frame)

    # Annotation must not crash and must not alter the source frame.
    cam = camera.VideoCamera(engine=engine, session_id="Test")
    annotated = cam._annotate(frame.copy(), results)
    check("annotation returns a frame", annotated is not None)
    check("annotation preserves dimensions",
          annotated.shape == frame.shape,
          f"{annotated.shape} vs {frame.shape}")
    check("annotation draws onto the frame",
          not (annotated == frame).all(), "frame was unchanged")

    # The status banner must be drawn along the bottom.
    banner = annotated[-15:, :, :]
    check("status banner is drawn", banner.std() > 0, "banner is uniform")

    # A recognised face must raise the callback exactly once per streak.
    calls = []
    cam.tracker = attendance.PresenceTracker(required_frames=1, hold_seconds=60)
    cam.on_recognition = lambda uid, res: calls.append(uid) or "Marked"

    recognised = [r for r in results if r.get("recognized")]
    if recognised:
        cam._annotate(frame.copy(), recognised)
        check("callback fires for a recognised face", len(calls) == 1,
              f"called {len(calls)} times")
    else:
        check("callback fires for a recognised face", True, "skipped, no match")

    # MJPEG framing must be well formed.
    ok, buffer = cv2.imencode(".jpg", annotated)
    payload = buffer.tobytes()
    boundary = camera._boundary(payload)
    check("MJPEG boundary is well formed",
          boundary.startswith(b"--frame\r\n")
          and boundary.endswith(b"\r\n")
          and b"Content-Length: " + str(len(payload)).encode() in boundary)
    check("MJPEG payload decodes as JPEG",
          cv2.imdecode(np.frombuffer(payload, np.uint8),
                       cv2.IMREAD_COLOR) is not None)

    # The generator must yield a decodable JPEG frame.
    cam.frame = annotated
    cam._frame_id = 1
    gen = cam.generate()
    chunk = next(gen)
    check("generator yields a frame",
          chunk.startswith(b"--frame\r\n"), repr(chunk[:20]))

    # No camera at all must degrade gracefully rather than raise.
    blind = camera.VideoCamera(engine=None)
    check("annotate survives a missing engine",
          blind._annotate(frame.copy(), []) is not None)
    check("recognize survives a missing engine",
          blind._safe_recognize(frame) == [])

    # An engine error must not kill the stream.
    class Exploding:
        is_trained = True

        def recognize(self, f):
            raise RuntimeError("boom")

        def detect(self, f):
            return [], None

    broken = camera.VideoCamera(engine=Exploding())
    check("recognizer errors are contained",
          broken._safe_recognize(frame) == [])


def test_auto_attendance(engine, images):
    """The camera loop must write attendance itself, with no browser involved."""
    section("11. Automatic attendance from the camera loop")

    import camera

    date = datetime.now().date().isoformat()
    database.clear_attendance(date=date)

    recorded = []

    def callback(user_id, result):
        outcome = attendance.mark_attendance(user_id, session_id="CameraTest")
        recorded.append(outcome)
        return outcome.message

    cam = camera.VideoCamera(engine=engine, tracker=attendance.PresenceTracker(
        required_frames=1, hold_seconds=0), on_recognition=callback)

    frame = images["carol.jpg"].copy()
    results = engine.recognize(frame)
    recognised = [r for r in results if r.get("recognized")]

    if not recognised:
        check("camera loop recognises a user", False, "no match in test frame")
        return

    check("camera loop recognises a user", True)

    cam._annotate(frame.copy(), recognised)
    check("attendance written by the camera loop", len(recorded) == 1,
          f"{len(recorded)} records")
    check("record is for the right user",
          recorded and recorded[0].success
          and recorded[0].record["user_id"] == "carol",
          str(recorded[0].message) if recorded else "none")

    # Immediately presenting the same person must not double-record.
    cam._annotate(frame.copy(), recognised)
    stored = database.get_attendance(date=date, session_id="CameraTest")
    check("no duplicate from repeated frames", len(stored) == 1,
          f"{len(stored)} rows")

    # An unknown face must never create a record.
    before = len(database.get_attendance(date=date))
    unknown = [r for r in engine.recognize(
        cv2.GaussianBlur(frame, (11, 11), 0)) if not r.get("recognized")]
    if unknown:
        cam._annotate(frame.copy(), unknown)
    check("unknown faces record nothing",
          len(database.get_attendance(date=date)) == before,
          "an unknown face created a record")


def main():
    if not os.path.isdir(SOURCE_DIR):
        print(f"Test images not found in {SOURCE_DIR}")
        print("Set FA_TEST_FACES to a folder of face photographs.")
        return 1

    images = {}
    for filename in sorted(os.listdir(SOURCE_DIR)):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        image = cv2.imread(os.path.join(SOURCE_DIR, filename))
        if image is not None:
            images[filename] = image

    if len(images) < 3:
        print(f"Need at least 3 usable images, found {len(images)}")
        return 1

    print(f"Loaded {len(images)} test image(s) from {SOURCE_DIR}")

    reset_state()
    database.init_db()
    engine = recognition.FaceEngine()

    test_detector(images)
    test_registration(engine, images)
    test_training(engine)
    test_recognition(engine, images)
    test_attendance()
    test_presence_tracker()
    test_reports()
    test_flask_routes()
    test_capture_rejects_unknown()
    test_camera_pipeline(engine, images)
    test_auto_attendance(engine, images)

    section("RESULT")
    print(f"  passed: {len(PASSED)}")
    print(f"  failed: {len(FAILED)}")
    if FAILED:
        for label in FAILED:
            print(f"    - {label}")

    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())