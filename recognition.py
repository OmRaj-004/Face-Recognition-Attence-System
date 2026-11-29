"""
Face detection and recognition engine.

Detection backends
------------------
``yunet`` (default)
    A small DNN detector from the OpenCV model zoo. It handles tilted
    faces, glasses and poor lighting far better than a Haar cascade. The
    232 KB model file lives in ``models/``.

``haar`` (fallback)
    The classic ``CascadeClassifier``. Available automatically if the YuNet
    model file is missing, so the project still runs.

Recognition backends
--------------------
``lbph`` (default)
    OpenCV's Local Binary Patterns Histogram recognizer. Ships inside
    ``opencv-contrib-python``, so there is nothing to compile and no model
    download. This is the beginner-friendly option.

``dlib`` (optional)
    The ``face_recognition`` package, which produces 128-dimensional
    embeddings. Requires dlib. Selected automatically when the package is
    importable, and set explicitly with ``FA_BACKEND=dlib``.

Both recognition backends expose the same interface: ``train``, ``match``,
``save`` and ``load``. Switching backend requires retraining.
"""

import json
import os
import threading
from collections import defaultdict

import cv2
import numpy as np

import config
import database

# OpenCV 5's DNN graph engine prints a warning every time a network is loaded
# ("Targets are not supported by the new graph engine"). It is harmless and
# would otherwise flood the console, so warnings and errors are silenced.
try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except (AttributeError, cv2.error):  # older OpenCV, or no logging module
    pass


class RecognitionError(RuntimeError):
    """Raised when the engine cannot be initialised or trained."""


def crop_face_region(image, box):
    """
    Crop a face from an image using a single shared geometry.

    Both registration and live recognition must crop identically: if training
    samples and inference frames are framed differently, LBPH compares
    inconsistent features and accuracy collapses. Everything that produces a
    face crop goes through this function.

    Returns the crop resized to FACE_NORMALISED_SIZE, or None if the box
    falls entirely outside the image.
    """
    x, y, w, h = box[:4]
    padding = int(config.FACE_CROP_PADDING * min(w, h))

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(image.shape[1], x + w + padding)
    y2 = min(image.shape[0], y + h + padding)

    if x2 <= x1 or y2 <= y1:
        return None

    crop = image[y1:y2, x1:x2]
    return cv2.resize(crop, (config.FACE_NORMALISED_SIZE,
                             config.FACE_NORMALISED_SIZE),
                      interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------
class LBPHBackend:
    """OpenCV LBPH: fast, dependency-free, reasonably accurate in good light."""

    name = "lbph"
    #: LBPH's predict() returns a confidence where LOWER means a better match.
    threshold = config.LBPH_MATCH_THRESHOLD

    def __init__(self):
        self._recognizer = cv2.face.LBPHFaceRecognizer_create()
        self._labels = {}   # int label -> user_id
        self._faces = []    # list of (user_id, [images])
        self._trained = False

    def load_images(self, user_id, images):
        """Convert BGR frames to the grayscale samples LBPH expects."""
        return [self._prepare(image) for image in images]

    @staticmethod
    def _prepare(image):
        """
        Shared preprocessing for training and matching.

        Both paths must use identical preprocessing, otherwise the model is
        trained on features that differ from the ones it is asked to compare.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) \
            if image.ndim == 3 else image

        if config.LBPH_EQUALIZE:
            gray = cv2.equalizeHist(gray)

        size = config.LBPH_IMAGE_SIZE
        return cv2.resize(gray, (size, size))

    def train(self, faces):
        """faces: list of (user_id, [prepared grayscale images])."""
        self._faces = faces
        self._labels = {}

        if not faces:
            self._recognizer.clear()
            self._trained = False
            return 0

        images, labels = [], []
        for index, (user_id, samples) in enumerate(faces):
            self._labels[index] = user_id
            for sample in samples:
                images.append(sample)
                labels.append(index)

        self._recognizer.clear()
        self._recognizer.train(images, np.array(labels, dtype=np.int32))
        self._trained = True
        return len(images)

    def match(self, face_gray):
        """
        Return (user_id, distance) for the closest match, or (None, None)
        when nothing is close enough.
        """
        if not self._trained:
            return None, None

        resized = self._prepare(face_gray)
        try:
            label, distance = self._recognizer.predict(resized)
        except cv2.error:
            return None, None

        # label is -1 when the recognizer could not classify the face at all.
        if label < 0 or label not in self._labels:
            return None, None

        # A distance of 0 is a perfect match, not a failure.
        if distance > self.threshold:
            return None, float(distance)

        return self._labels[label], float(distance)

    def save(self, model_path, labels_path):
        self._recognizer.write(model_path)
        with open(labels_path, "w", encoding="utf-8") as handle:
            json.dump(self._labels, handle)

    def load(self, model_path, labels_path):
        if not (os.path.exists(model_path) and os.path.exists(labels_path)):
            return False
        try:
            self._recognizer.read(model_path)
            with open(labels_path, encoding="utf-8") as handle:
                self._labels = {int(k): v for k, v in json.load(handle).items()}
            self._trained = True
            return True
        except (cv2.error, ValueError, OSError):
            return False

    @property
    def is_trained(self):
        return self._trained


class DlibBackend:
    """128-d embeddings via the optional ``face_recognition`` package."""

    name = "dlib"
    threshold = config.EMBEDDING_MATCH_THRESHOLD

    def __init__(self):
        try:
            import face_recognition  # noqa: F401
        except ImportError as error:
            raise RecognitionError(
                "The 'dlib' backend needs the face_recognition package. "
                "Install it with: pip install face_recognition  "
                "(or use the default 'lbph' backend)."
            ) from error

        self._face_recognition = face_recognition
        self._encodings = []   # list of np.ndarray
        self._user_ids = []    # parallel list of user_id
        self._trained = False

    def load_images(self, user_id, images):
        encodings = []
        for image in images:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            # Upscale small faces; dlib's detector expects reasonable size.
            if min(rgb.shape[:2]) < 320:
                scale = 320 / min(rgb.shape[:2])
                rgb = cv2.resize(
                    rgb, (0, 0), fx=scale, fy=scale,
                    interpolation=cv2.INTER_CUBIC,
                )
            found = self._face_recognition.face_encodings(rgb)
            if found:
                encodings.append(found[0])
        return encodings

    def train(self, faces):
        self._encodings, self._user_ids = [], []
        for user_id, samples in faces:
            for encoding in samples:
                self._encodings.append(encoding)
                self._user_ids.append(user_id)

        if not self._encodings:
            self._trained = False
            return 0

        self._trained = True
        return len(self._encodings)

    def match(self, face_gray):
        if not self._trained:
            return None, None

        rgb = cv2.cvtColor(face_gray, cv2.COLOR_GRAY2RGB)
        found = self._face_recognition.face_encodings(rgb)
        if not found:
            return None, None

        distances = self._face_recognition.face_distance(self._encodings, found[0])
        index = int(np.argmin(distances))
        distance = float(distances[index])

        if distance > self.threshold:
            return None, distance
        return self._user_ids[index], distance

    def save(self, model_path, labels_path):
        # Pickle-free storage: numpy handles the array, JSON the ids.
        np.savez_compressed(model_path, encodings=np.array(self._encodings))
        with open(labels_path, "w", encoding="utf-8") as handle:
            json.dump(self._user_ids, handle)

    def load(self, model_path, labels_path):
        if not (os.path.exists(model_path) and os.path.exists(labels_path)):
            return False
        try:
            with np.load(model_path, allow_pickle=False) as data:
                self._encodings = list(data["encodings"])
            with open(labels_path, encoding="utf-8") as handle:
                self._user_ids = json.load(handle)
            self._trained = len(self._encodings) > 0
            return self._trained
        except (OSError, ValueError, KeyError):
            return False

    @property
    def is_trained(self):
        return self._trained


# --------------------------------------------------------------------------
# Detectors
# --------------------------------------------------------------------------
class YuNetDetector:
    """
    DNN face detector (OpenCV model zoo).

    Handles profile-ish angles, glasses and dim lighting much better than a
    Haar cascade, at a modest CPU cost. YuNet is shape-aware, so it also
    returns five facial landmarks (eyes, nose, mouth corners) per face.
    """

    name = "yunet"

    def __init__(self, model_path=config.YUNET_PATH):
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RecognitionError(
                "cv2.FaceDetectorYN is unavailable. OpenCV 4.5.4+ is required "
                "for the YuNet detector."
            )
        if not os.path.exists(model_path):
            raise RecognitionError(
                f"YuNet model not found at {model_path}. "
                "See README.md for the download command."
            )

        self._model_path = model_path
        # FaceDetectorYN needs the input size up front, so it is recreated
        # whenever the frame dimensions change.
        self._detector = None
        self._input_size = (0, 0)

    def _ensure_detector(self, width, height):
        size = (int(width), int(height))
        if self._detector is None or self._input_size != size:
            self._detector = cv2.FaceDetectorYN.create(
                self._model_path, "",
                size,
                config.YUNET_SCORE_THRESHOLD,
                config.YUNET_NMS_THRESHOLD,
                config.YUNET_TOP_K,
            )
            self._input_size = size
        return self._detector

    def detect(self, frame):
        """Return [(x, y, w, h, score), ...]."""
        height, width = frame.shape[:2]
        detector = self._ensure_detector(width, height)

        # FaceDetectorYN expects BGR, which is what OpenCV already gives us.
        _, faces = detector.detect(frame)
        if faces is None:
            return []

        results = []
        for face in faces:
            x, y, w, h = (int(value) for value in face[:4])
            score = float(face[-1])
            if w >= config.MIN_FACE_SIZE and h >= config.MIN_FACE_SIZE:
                results.append((x, y, w, h, score))
        return results


class HaarDetector:
    """Classic Haar cascade detector. CPU-only and needs no model download."""

    name = "haar"

    def __init__(self, cascade_path=config.HAARCASCADE_PATH):
        if not os.path.exists(cascade_path):
            bundled = None
            try:
                bundled = os.path.join(cv2.data.haarcascades,
                                       "haarcascade_frontalface_default.xml")
            except Exception:
                bundled = None

            if bundled and os.path.exists(bundled):
                cascade_path = bundled
            else:
                raise RecognitionError(
                    f"Haar cascade not found at {cascade_path}. "
                    "See README.md for the download command."
                )

        self._classifier = cv2.CascadeClassifier(cascade_path)
        if self._classifier.empty():
            raise RecognitionError(f"Could not load the cascade from {cascade_path}")

    def detect(self, frame):
        """Return [(x, y, w, h, score), ...]."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self._classifier.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(config.MIN_FACE_SIZE, config.MIN_FACE_SIZE),
        )
        return [(int(x), int(y), int(w), int(h), 1.0) for x, y, w, h in faces]


def build_detector(backend=None):
    """
    Create the requested detector, falling back to the other one if the
    preferred backend is unavailable. Detection failing entirely would make
    the whole system unusable, so degrading is better than raising.
    """
    preferred = backend or config.DETECTION_BACKEND
    order = [preferred] + [b for b in ("haar", "yunet") if b != preferred]

    errors = []
    for name in order:
        try:
            if name == "yunet":
                return YuNetDetector()
            if name == "haar":
                return HaarDetector()
        except RecognitionError as error:
            errors.append(f"{name}: {error}")

    raise RecognitionError(
        "No face detector could be initialised. " + " | ".join(errors)
    )


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
class FaceEngine:
    """
    Owns detection, the trained model and the user cache.

    A single instance is shared by the Flask routes and the webcam thread,
    so all access to the model and the cache is guarded by a lock.
    """

    def __init__(self, backend=None, detector=None):
        self.backend_name = backend or config.RECOGNITION_BACKEND
        self._lock = threading.RLock()
        self._user_cache = {}       # user_id -> {"name": str, "count": int}

        self.detector = detector or build_detector()
        self.backend = self._make_backend(self.backend_name)
        self.backend.load(config.LBPH_MODEL_PATH, config.LABELS_PATH)
        self.reload_users()

    # -- setup ---------------------------------------------------------
    @staticmethod
    def _make_backend(name):
        if name == "dlib":
            return DlibBackend()
        if name == "lbph":
            return LBPHBackend()
        raise RecognitionError(f"Unknown recognition backend: {name}")

    @staticmethod
    def backend_available(name):
        if name == "lbph":
            return hasattr(cv2, "face")
        if name == "dlib":
            try:
                import face_recognition  # noqa: F401
                return True
            except ImportError:
                return False
        return False

    # -- user cache ---------------------------------------------------
    def reload_users(self):
        """Refresh the in-memory list of registered users."""
        with self._lock:
            self._user_cache = {
                row["user_id"]: {
                    "name": row["name"],
                    "sample_count": row["sample_count"] or 0,
                }
                for row in database.list_users(active_only=True)
            }
        return len(self._user_cache)

    def user_name(self, user_id):
        with self._lock:
            return self._user_cache.get(user_id, {}).get("name", user_id)

    @property
    def registered_count(self):
        with self._lock:
            return len(self._user_cache)

    # -- dataset ------------------------------------------------------
    def dataset_path(self, user_id):
        return os.path.join(config.DATASET_DIR, user_id)

    def dataset_images(self, user_id):
        """Load a user's stored sample images as BGR arrays."""
        folder = self.dataset_path(user_id)
        if not os.path.isdir(folder):
            return []

        images = []
        for filename in sorted(os.listdir(folder)):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            path = os.path.join(folder, filename)
            image = cv2.imread(path)
            if image is not None:
                images.append(image)
        return images

    # -- training -----------------------------------------------------
    def train(self, verbose=True):
        """Retrain from every active user's stored sample images."""
        faces = []
        skipped = []

        for user_id in list(self._user_cache):
            images = self.dataset_images(user_id)
            if not images:
                skipped.append(user_id)
                continue

            prepared = self.backend.load_images(user_id, images)
            if not prepared:
                skipped.append(user_id)
                continue
            faces.append((user_id, prepared))

        count = self.backend.train(faces)
        self.backend.save(config.LBPH_MODEL_PATH, config.LABELS_PATH)

        if verbose:
            print(f"[recognition] trained on {count} sample(s) "
                  f"from {len(faces)} user(s)")
            if skipped:
                print(f"[recognition] skipped (no usable images): {skipped}")

        return count

    # -- detection & matching ----------------------------------------
    def detect(self, frame):
        """
        Detect faces in a BGR frame.

        Returns (faces, gray) where faces is [(x, y, w, h, score), ...] and
        gray is the grayscale version used for matching.
        """
        faces = self.detector.detect(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return faces, gray

    def match(self, face_gray):
        """Match a cropped, grayscale face. Returns (user_id, distance)."""
        try:
            with self._lock:
                return self.backend.match(face_gray)
        except RecognitionError:
            raise
        except Exception:
            return None, None

    def recognize(self, frame):
        """
        Detect and identify every face in a frame.

        Returns a list of dicts with the bounding box, resolved user info and
        the match confidence.
        """
        faces, _ = self.detect(frame)
        results = []
        threshold = self.backend.threshold

        for face in faces:
            # Use the same crop geometry as registration so the model sees a
            # consistent framing at training and inference time.
            crop = crop_face_region(frame, face)
            if crop is None:
                continue

            gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            user_id, distance = self.match(gray_crop)

            # Both backends treat a lower distance as a better match, so the
            # same normalisation works for both once scaled by the threshold.
            confidence = 0.0 if distance is None else max(
                0.0, min(1.0, 1.0 - (distance / threshold))
            )

            x, y, w, h = (int(value) for value in face[:4])
            results.append({
                "box": (x, y, w, h),
                "user_id": user_id,
                "name": self.user_name(user_id) if user_id else "Unknown",
                "distance": None if distance is None else round(distance, 2),
                "confidence": round(confidence, 3),
                "recognized": user_id is not None,
            })

        return results

    # -- registration helpers ----------------------------------------
    def add_sample(self, user_id, image):
        """Save one sample image for a user and return its path."""
        folder = self.dataset_path(user_id)
        os.makedirs(folder, exist_ok=True)

        index = len(os.listdir(folder))
        path = os.path.join(folder, f"{user_id}_{index:03d}.jpg")
        cv2.imwrite(path, image)

        row = database.get_user(user_id)
        count = (row["sample_count"] if row else 0) or 0
        return path, count + 1

    def remove_samples(self, user_id):
        """Delete every stored sample image for a user."""
        folder = self.dataset_path(user_id)
        removed = 0
        if os.path.isdir(folder):
            for filename in os.listdir(folder):
                try:
                    os.remove(os.path.join(folder, filename))
                    removed += 1
                except OSError:
                    pass
            try:
                os.rmdir(folder)
            except OSError:
                pass
        return removed

    @property
    def is_trained(self):
        return self.backend.is_trained

    @property
    def threshold(self):
        return self.backend.threshold