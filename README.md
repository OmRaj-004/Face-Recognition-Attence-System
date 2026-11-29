# Face Recognition Attendance System

A web-based attendance system that identifies people through a webcam and
records attendance automatically. Built with Python, OpenCV and Flask.

```
Person walks up → webcam frame → face detected → matched against registered
faces → backend validates the match → attendance stored → dashboard updates
```

---

## Features

| Feature | Where it lives |
|---|---|
| Face detection from a live webcam | `camera.py`, `recognition.py` |
| Face recognition against registered users | `recognition.py` |
| Automatic attendance with no manual entry | `attendance.py` |
| Duplicate prevention (per user, per session, per day) | `database.py` |
| Admin dashboard with statistics and trends | `templates/dashboard.html` |
| Attendance reports filtered by date, user, session | `templates/attendance.html` |
| CSV and Excel export | `app.py` → `/export` |
| Unknown faces never create a record | `attendance.py` |
| Present / Late classification | `attendance.py` |
| Admin login with hashed passwords | `database.py`, `app.py` |
| User registration with multi-sample capture | `templates/register.html` |

---

## Requirements

- **Python 3.10+** (developed and tested on 3.12)
- A webcam
- The two detector models in `models/` (already included)

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> Use `opencv-contrib-python`, not `opencv-python`. It is a drop-in
> replacement that also bundles `cv2.face`, which provides the LBPH
> recognizer.

### 2. Verify the detector models exist

```
models/face_detection_yunet.onnx              # 232 KB
models/haarcascade_frontalface_default.xml    # 930 KB
```

OpenCV 5 no longer ships the Haar cascade files, so they are stored in the
project. If you ever need to re-download them:

```bash
curl -L -o models/face_detection_yunet.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx

curl -L -o models/haarcascade_frontalface_default.xml \
  https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_frontalface_default.xml
```

### 3. Run

```bash
python app.py
```

Open <http://127.0.0.1:5000> and sign in with **`admin` / `admin123`**.

> Change `ADMIN_PASSWORD` and `SECRET_KEY` in `config.py` before using this
> for anything real.

### 4. Register people

Go to **Register**, enter a name and user ID, then capture several samples.
Good lighting and a few different angles measurably improve accuracy. The
model retrains automatically each time a user is added.

---

## Project structure

```
.
├── app.py              # Flask app, routes, exports
├── config.py           # Every tunable value lives here
├── camera.py           # Webcam capture, annotation, MJPEG streaming
├── recognition.py      # Detectors + recognition backends
├── attendance.py       # All attendance rules live here
├── database.py         # SQLite schema and queries
├── test_system.py      # 71 end-to-end checks
├── requirements.txt
├── models/             # Face detector model files
├── dataset/            # Registration images, one folder per user
├── encodings/          # Trained model + label map
├── templates/          # Jinja templates
├── static/             # CSS and JavaScript
└── attendance.db       # SQLite database (created on first run)
```

---

## How it works

### Recognition

Two independent choices, both switchable.

**Detection** — `recognition.build_detector()`

- `yunet` (default): a small DNN detector. Handles tilted faces, glasses and
  dim lighting far better than a cascade.
- `haar`: the classic cascade. Used automatically if the YuNet model file
  is missing, so the project still runs.

**Matching** — `recognition.LBPHBackend` or `DlibBackend`

- `lbph` (default): OpenCV's Local Binary Patterns Histogram. No extra
  dependencies and no model download.
- `dlib`: 128-dimensional embeddings via the `face_recognition` package.
  More accurate, but dlib has no prebuilt Windows wheel.

Both backends implement `train`, `match`, `save` and `load`, so swapping is a
config change plus a retrain.

### Duplicate prevention

Enforced twice, and the database is the real guarantee:

1. A `UNIQUE` constraint on `(user_id, attendance_date, session_id)`. This
   holds even under simultaneous requests or across restarts.
2. An explicit check in `attendance.mark_attendance`, so the caller gets a
   readable message instead of a database exception.

The original in-memory `marked_today` set from the requirements document is
deliberately **not** used: it resets when the process restarts.

### Attendance is written by the backend

The webcam loop calls `attendance.mark_attendance()` directly, in-process.
The browser only displays frames and polls `/api/status`. It cannot mark
attendance, and refreshing the page mid-scan cannot interrupt a recognition
in progress. This follows the requirements document, which explicitly asks
that attendance be saved by a dedicated backend function rather than by the
browser submitting every frame.

### Avoiding false positives

- A face must match on **3 consecutive frames** before attendance is written
  (`PresenceTracker`), so a single noisy frame cannot mark someone present.
- An 8-second cooldown stops one person being logged repeatedly.
- Faces below `MIN_FACE_SIZE` pixels are ignored as unreliable.

---

## Configuration

Everything is in `config.py`. The most important values:

| Setting | Default | Meaning |
|---|---|---|
| `LBPH_MATCH_THRESHOLD` | `60` | Max match distance. **Tune on your own data.** |
| `LBPH_IMAGE_SIZE` | `128` | Sample size. 96–128 works; 200 breaks LBPH. |
| `CONFIDENCE_FRAMES` | `3` | Frames a match must persist |
| `SESSION_START_TIME` | `09:00` | Used to classify Present vs Late |
| `LATE_GRACE_MINUTES` | `10` | Grace period before "Late" |
| `ATTENDANCE_WINDOW_START/END` | unset | Optional time window, e.g. `08:00`/`17:00` |
| `REGISTRATION_SAMPLES` | `5` | Samples captured per person |
| `CAMERA_INDEX` | `0` | Webcam index |

Any of these can also be set as an environment variable:

```bash
FA_LBPH_THRESHOLD=50 FA_CAMERA_INDEX=1 python app.py
```

### Tuning the threshold

There is no universal correct value. It depends on your camera, lighting and
how much people move between registration and the live feed. To find a good
value for your setup:

1. Register several people in realistic lighting.
2. Watch the server console while they walk up to the camera.
3. Note the distances for genuine matches and for strangers.
4. Set the threshold between the two groups.

A lower value means fewer false accepts but more false rejects.

---

## Tests

```bash
python test_system.py
```

Runs 71 checks against real photographs covering detection, registration,
training, recognition accuracy, duplicate prevention, session handling,
late calculation, reporting, export, every route, camera annotation,
MJPEG framing, and automatic attendance.

It needs at least three face photographs:

```bash
set FA_TEST_FACES=C:\path\to\photos
python test_system.py
```

> The test **resets the database, dataset and model**. Point it at a scratch
> copy, not a database you care about.

---

## API

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Home and live scanner |
| `/login`, `/logout` | GET/POST | Admin authentication |
| `/register` | GET/POST | Register a user |
| `/register/capture` | POST | Store one face sample (multipart) |
| `/video_feed` | GET | MJPEG stream of annotated frames |
| `/mark_attendance` | POST | Manual/API attendance marking |
| `/api/status` | GET | Live camera and attendance status |
| `/camera/start`, `/camera/stop` | POST | Control the camera |
| `/attendance` | GET | Records with filters |
| `/dashboard` | GET | Statistics and trends |
| `/export` | GET | `?format=csv` or `?format=xlsx` |
| `/users` | GET | Manage users |
| `/train` | POST | Retrain the model |

---

## Troubleshooting

**"No webcam detected"**
Another app is using the camera. Close it, or set `CAMERA_INDEX=1` in
`config.py`.

**Faces are not recognised**
In order of likelihood:
1. The threshold is too strict. Lower `LBPH_MATCH_THRESHOLD`.
2. Too few registration samples, or poor lighting during capture.
3. The person is too far away. Raise `MIN_FACE_SIZE` to reject distant faces,
   or move the camera closer.

**Everyone is "Unknown" after registering**
The model was not retrained. Press **Retrain model** on the Users page.

**Camera works but the page shows no video**
Only one process can hold the camera. Make sure a previous `python app.py`
is not still running, and that the Flask debug reloader is not starting two
copies — set `FA_DEBUG=0` if you see this.

---

## Limitations

These are real constraints, not oversights.

- **No liveness detection.** A printed photograph will be recognised. This
  is not suitable for high-stakes attendance or access control without
  adding anti-spoofing.
- **Biometric data is stored unencrypted** in `dataset/`. The database
  password is hashed, but face images are not. Protect the filesystem and
  restrict access.
- **LBPH is weak.** It performs well with a fixed camera and consistent
  lighting, and poorly with large changes in pose, lighting or image size.
  For larger deployments, switch to the `dlib` backend or a modern
  embedding model.
- **Development server only.** `app.run()` is not suitable for production.
  Use gunicorn or waitress behind a real WSGI server.
- **Face photos are personal data.** Registration implies consent, and
  deleting a user removes their samples and records.

## Licence and model attribution

The bundled models come from the [OpenCV model zoo](https://github.com/opencv/opencv_zoo)
and the [OpenCV project](https://github.com/opencv/opencv), both under the
Apache 2.0 licence.