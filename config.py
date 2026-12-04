"""
Central configuration for the Face Recognition Attendance System.

Every tunable value lives here so that thresholds, paths and session
rules can be adjusted in one place instead of hunting through modules.
"""

import os

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
ENCODINGS_DIR = os.path.join(BASE_DIR, "encodings")
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# LBPH model + label map produced by the recognition engine
LBPH_MODEL_PATH = os.path.join(ENCODINGS_DIR, "lbph_model.yml")
LABELS_PATH = os.path.join(ENCODINGS_DIR, "labels.json")

# Cached 128-d embeddings when the optional `face_recognition` backend is used
EMBEDDINGS_PATH = os.path.join(ENCODINGS_DIR, "embeddings.npz")

# --------------------------------------------------------------------------
# PostgreSQL database
# --------------------------------------------------------------------------
# The system now uses PostgreSQL instead of SQLite. Set these via environment
# variables or edit the defaults below.
#
# Example:
#   FA_DB_HOST=127.0.0.1 FA_DB_PORT=5432 FA_DB_NAME=face_attendance \
#   FA_DB_USER=fa_user FA_DB_PASSWORD=fa_password python app.py
DB_HOST = os.environ.get("FA_DB_HOST", "127.0.0.1")
DB_PORT = int(os.environ.get("FA_DB_PORT", "5432"))
DB_NAME = os.environ.get("FA_DB_NAME", "face_attendance")
DB_USER = os.environ.get("FA_DB_USER", "fa_user")
DB_PASSWORD = os.environ.get("FA_DB_PASSWORD", "fa_password")

# Legacy SQLite path (no longer used by database.py; kept for reference).
DATABASE_PATH = os.path.join(BASE_DIR, "attendance.db")

for _directory in (DATASET_DIR, ENCODINGS_DIR, MODEL_DIR):
    os.makedirs(_directory, exist_ok=True)


# --------------------------------------------------------------------------
# Face detection models
# --------------------------------------------------------------------------
# OpenCV 4.x bundled the Haar cascade XMLs inside the cv2 package. OpenCV 5.0
# no longer ships them, so models are stored in this project instead. If the
# files are missing, see README.md for the download command.
YUNET_PATH = os.path.join(MODEL_DIR, "face_detection_yunet.onnx")
HAARCASCADE_PATH = os.path.join(MODEL_DIR, "haarcascade_frontalface_default.xml")

# YuNet detection settings. A higher score threshold means fewer false
# positives but may miss faces that are small or poorly lit.
YUNET_SCORE_THRESHOLD = float(os.environ.get("FA_YUNET_SCORE", "0.6"))
YUNET_NMS_THRESHOLD = 0.3
YUNET_TOP_K = 5000

# "yunet" -> DNN detector (more accurate, works in poor lighting)
# "haar"  -> classic cascade (fast, CPU-only fallback)
DETECTION_BACKEND = os.environ.get("FA_DETECTOR", "yunet")


# --------------------------------------------------------------------------
# Camera
# --------------------------------------------------------------------------
CAMERA_INDEX = int(os.environ.get("FA_CAMERA_INDEX", "0"))
# Optional video file path or IP/phone camera stream URL (e.g. DroidCam / RTSP).
# When set, VideoCamera uses this instead of local webcam indices.
CAMERA_SOURCE = os.environ.get("FA_CAMERA_SOURCE", None)
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS = 30


# --------------------------------------------------------------------------
# Recognition
# --------------------------------------------------------------------------
# "lbph"  -> OpenCV Local Binary Patterns Histogram (default, no dlib needed)
# "dlib"  -> `face_recognition` 128-d embeddings (optional dependency)
RECOGNITION_BACKEND = os.environ.get("FA_BACKEND", "lbph")

# Maximum euclidean distance for an LBPH match. Lower = stricter.
#
# LBPH distance 0 means an identical image; higher means less similar. There
# is no universal value: it depends on lighting, camera, how much the face
# moves between registration and the live feed, and the number of registered
# users. 60 is a reasonable middle ground -- genuine matches measured around
# 50-55 on varied real-world photos, while different people land well above
# 70. TUNE THIS ON YOUR OWN DATA before relying on it, and expect to lower
# it for a fixed camera position.
LBPH_MATCH_THRESHOLD = float(os.environ.get("FA_LBPH_THRESHOLD", "60"))

# LBPH samples images on an 8x8 grid by default. That grid suits images
# around 96-128 px: at 200 px each cell is too coarse and discrimination
# collapses, at very small sizes the histogram is too noisy.
LBPH_IMAGE_SIZE = int(os.environ.get("FA_LBPH_SIZE", "128"))

# Histogram equalisation before training and matching. Neutral in most cases
# but it stabilises results under uneven lighting.
LBPH_EQUALIZE = os.environ.get("FA_LBPH_EQUALIZE", "1") == "1"

# Maximum euclidean distance for a `face_recognition` embedding match.
# The reference implementation uses 0.6 as a practical strict value.
EMBEDDING_MATCH_THRESHOLD = float(os.environ.get("FA_EMBED_THRESHOLD", "0.55"))

# Minimum size (in pixels) a face must occupy to be accepted. Guards against
# matching tiny, unreliable detections far away from the camera.
MIN_FACE_SIZE = 80

# Fraction of the face box added as margin when cropping. Training samples and
# live frames MUST be cropped the same way, otherwise the model is trained on
# a different framing than it sees at inference time and accuracy collapses.
FACE_CROP_PADDING = 0.25

# Side length that every face crop is normalised to before training.
FACE_NORMALISED_SIZE = 200

# Number of frames a face must persist before attendance is recorded. Filters
# out one-off false positives from noisy detection.
CONFIDENCE_FRAMES = 3

# How long (seconds) a person is considered "just seen" before the counter resets.
PRESENCE_HOLD_SECONDS = 8


# --------------------------------------------------------------------------
# Registration
# --------------------------------------------------------------------------
# Number of sample images captured per user. More samples = better accuracy.
REGISTRATION_SAMPLES = 5

# Minimum usable samples; below this the registration is rejected.
MIN_REGISTRATION_SAMPLES = 2


# --------------------------------------------------------------------------
# Attendance sessions
# --------------------------------------------------------------------------
DEFAULT_SESSION_ID = "default"

# Session start time used to classify Present vs Late.
SESSION_START_TIME = os.environ.get("FA_SESSION_START", "09:00")

# Grace period in minutes after SESSION_START_TIME before marking "Late".
LATE_GRACE_MINUTES = int(os.environ.get("FA_LATE_GRACE", "10"))

# Only allow marking attendance during these hours (24h clock).
# Set to None to disable the time window.
ATTENDANCE_WINDOW_START = os.environ.get("FA_WINDOW_START", None)
ATTENDANCE_WINDOW_END = os.environ.get("FA_WINDOW_END", None)

# Named sessions the admin can pick from in the dashboard UI.
CONFIGURED_SESSIONS = ["Morning", "Afternoon", "Evening"]


# --------------------------------------------------------------------------
# Security
# --------------------------------------------------------------------------
SECRET_KEY = os.environ.get("FA_SECRET_KEY", "dev-secret-change-me-in-production")
SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = "Lax"

# Default administrator, created automatically on first run.
ADMIN_USERNAME = os.environ.get("FA_ADMIN_USER", "admin")
ADMIN_PASSWORD = os.environ.get("FA_ADMIN_PASS", "admin123")


# --------------------------------------------------------------------------
# Web server
# --------------------------------------------------------------------------
HOST = os.environ.get("FA_HOST", "127.0.0.1")
PORT = int(os.environ.get("FA_PORT", "5000"))
DEBUG = os.environ.get("FA_DEBUG", "1") == "1"