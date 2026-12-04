"""
Webcam capture, processing and streaming.

A single background thread owns the camera. It grabs frames, runs them
through the recognition engine, draws the annotations and stores the latest
annotated frame in a buffer.

Browsers then pull that buffer through the MJPEG generator. Only one process
reads the camera no matter how many people watch the feed, and a browser
that refreshes mid-scan cannot disturb an in-progress recognition.
"""

import os
import threading
import time

import cv2
import numpy as np

import config

# BGR colours for the overlay
COLOR_KNOWN = (0, 200, 0)      # green
COLOR_UNKNOWN = (0, 0, 220)    # red
COLOR_UNKNOWN_TEXT = (0, 0, 220)
COLOR_TEXT = (255, 255, 255)
COLOR_PANEL = (30, 30, 30)


class VideoCamera:
    """
    Background webcam reader with a shared latest-frame buffer.

    Usage:
        camera = VideoCamera()
        camera.start()
        frame = camera.read()           # latest annotated frame
        camera.stop()
    """

    def __init__(self, engine=None, tracker=None, on_recognition=None,
                 session_id=None):
        """
        Parameters
        ----------
        engine
            A ``recognition.FaceEngine``. Created lazily if omitted.
        tracker
            An ``attendance.PresenceTracker`` used to debounce matches.
        on_recognition
            Callback invoked as ``on_recognition(result)`` when attendance
            is recorded. Runs in the camera thread, so it should be quick.
        session_id
            Session label passed to the attendance service.
        """
        self.engine = engine
        self.tracker = tracker
        self.on_recognition = on_recognition
        self.session_id = session_id

        self._capture = None
        self._thread = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        self.frame = None            # latest annotated BGR frame
        self.raw_frame = None        # latest unannotated BGR frame
        self._frame_id = 0           # increments on each new frame
        self._read_frame_id = 0      # what the last consumer received

        self.error = None
        self.fps = 0.0
        self.frame_count = 0
        self.last_recognition = None
        self.started_at = None

    # -- lifecycle ----------------------------------------------------
    def start(self):
        """Open the camera and begin the background capture thread."""
        if self._thread is not None and self._thread.is_alive():
            return True

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._update_loop, name="camera-loop", daemon=True
        )
        self._thread.start()
        return True

    def stop(self):
        """Stop the capture thread and release the camera."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None
        self._release()
        self.started_at = None

    def _release(self):
        with self._lock:
            if self._capture is not None:
                self._capture.release()
                self._capture = None

    @property
    def is_running(self):
        return self._thread is not None and self._thread.is_alive()

    # -- capture ------------------------------------------------------
    def _open_camera(self):
        """Try CAMERA_SOURCE (stream/file), then configured and fallback indices."""
        if config.CAMERA_SOURCE:
            capture = cv2.VideoCapture(config.CAMERA_SOURCE)
            if capture.isOpened():
                self.error = None
                return capture
            capture.release()
            return None

        candidates = [config.CAMERA_INDEX]
        candidates += [i for i in range(3) if i != config.CAMERA_INDEX]
        apis = [cv2.CAP_ANY, cv2.CAP_DSHOW] if os.name == "nt" else [cv2.CAP_ANY]

        for index in candidates:
            for api in apis:
                capture = cv2.VideoCapture(index, api)
                if not capture.isOpened():
                    capture.release()
                    continue

                capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
                capture.set(cv2.CAP_PROP_FPS, config.FPS)

                # Some drivers ignore the width/height request; confirm real size.
                width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
                if not width or width < 100:
                    capture.release()
                    continue

                if config.CAMERA_INDEX != index:
                    print(f"[camera] falling back to camera index {index}")
                self.error = None
                return capture

        return None

    def _update_loop(self):
        self._capture = self._open_camera()
        if self._capture is None:
            if config.CAMERA_SOURCE:
                self.error = (
                    f"Could not open camera source '{config.CAMERA_SOURCE}'. "
                    "Check the path or stream URL."
                )
            else:
                self.error = (
                    "No webcam detected. Connect a webcam, close other apps using it, "
                    "or set FA_CAMERA_SOURCE to a stream URL / video file."
                )
            print(f"[camera] {self.error}")
            return

        is_file_source = bool(config.CAMERA_SOURCE and os.path.isfile(config.CAMERA_SOURCE))
        self.started_at = time.time()
        last_time = time.time()
        fps_frames = 0

        while not self._stop_event.is_set():
            success, frame = self._capture.read()
            if not success or frame is None:
                if is_file_source:
                    # Loop video file back to the beginning for continuous demo/testing.
                    self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.01)
                continue

            results = self._safe_recognize(frame)
            annotated = self._annotate(frame.copy(), results)

            with self._lock:
                self.raw_frame = frame
                self.frame = annotated
                self._frame_id += 1
                self.frame_count += 1

            fps_frames += 1
            now = time.time()
            if now - last_time >= 1.0:
                self.fps = fps_frames / (now - last_time)
                fps_frames, last_time = 0, now

        self._release()

    def _safe_recognize(self, frame):
        """Run recognition, tolerating a missing or untrained engine."""
        if self.engine is None:
            return []

        if not self.engine.is_trained:
            # Nothing to match against yet, but still draw boxes so the
            # operator can frame their face correctly during registration.
            try:
                faces, _ = self.engine.detect(frame)
            except Exception as error:
                print(f"[camera] detection error: {error}")
                return []
            return [{
                "box": tuple(int(value) for value in face[:4]),
                "user_id": None, "name": "Unknown", "distance": None,
                "confidence": 0.0, "recognized": False,
            } for face in faces]

        try:
            return self.engine.recognize(frame)
        except Exception as error:  # keep the stream alive on any error
            print(f"[camera] recognition error: {error}")
            return []

    # -- attendance hook ----------------------------------------------
    def _maybe_mark(self, results):
        """
        Record attendance for a confidently recognised face.

        Called from the capture loop. The streak requirement plus the
        cooldown in PresenceTracker stop the same person being logged twice.
        """
        if self.tracker is None or self.on_recognition is None:
            return

        for result in results:
            if not result.get("recognized"):
                continue

            user_id = result["user_id"]
            if not self.tracker.observe(user_id):
                continue

            try:
                outcome = self.on_recognition(user_id, result)
            except Exception as error:
                print(f"[camera] attendance callback failed: {error}")
                continue

            if outcome is not None:
                self.last_recognition = {
                    "user_id": user_id,
                    "name": result.get("name"),
                    "time": time.strftime("%H:%M:%S"),
                    "result": outcome,
                }

    # -- drawing ------------------------------------------------------
    def _annotate(self, frame, results):
        height, width = frame.shape[:2]
        thickness = 2 if width > 640 else 1

        for result in results:
            x, y, w, h = result["box"]
            recognized = result.get("recognized")
            color = COLOR_KNOWN if recognized else COLOR_UNKNOWN

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)

            name = result.get("name") or "Unknown"
            label = name
            if recognized and result.get("distance") is not None:
                label = f"{name}  {int(result['confidence'] * 100)}%"

            _put_label(frame, label, (x, y), color, thickness)

            if not recognized:
                _put_label(frame, "Unknown", (x, y + h + 20),
                           COLOR_UNKNOWN_TEXT, thickness)

        self._maybe_mark(results)
        self._draw_status_bar(frame, results, width, height)
        return frame

    def _draw_status_bar(self, frame, results, width, height):
        """Bottom banner: camera state, recognised count and session."""
        if not self.engine or not self.engine.is_trained:
            banner, color = "No trained model - register users first", COLOR_UNKNOWN
        else:
            known = sum(1 for r in results if r.get("recognized"))
            banner = f"Recognised: {known}/{len(results)}   "
            banner += f"Users: {self.engine.registered_count}   "
            banner += f"Session: {self.session_id or 'default'}   "
            banner += f"FPS: {self.fps:.0f}"
            color = COLOR_KNOWN if known else COLOR_TEXT

        cv2.rectangle(frame, (0, height - 30), (width, height), COLOR_PANEL, -1)
        cv2.putText(frame, banner, (10, height - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # -- consumers ----------------------------------------------------
    def read(self):
        """Return the latest annotated frame, or None if not started yet."""
        with self._lock:
            return self.frame

    def read_raw(self):
        """Return the latest unannotated frame (used during registration)."""
        with self._lock:
            return self.raw_frame

    def capture_still(self):
        """
        Grab a single clean frame for registration.

        Prefers the raw frame so registration images are never overlaid with
        boxes and names.
        """
        with self._lock:
            frame = self.raw_frame if self.raw_frame is not None else self.frame
            if frame is None:
                return None
            return frame.copy()

    def generate(self):
        """
        Yield JPEG-encoded frames for an MJPEG HTTP response.

        Each consumer tracks its own frame id, so one slow browser does not
        force the camera to slow down for everyone else.
        """
        import cv2 as _cv2  # local import keeps the module import cheap

        while True:
            with self._lock:
                frame = self.frame
                frame_id = self._frame_id

            if frame is not None and frame_id != self._read_frame_id:
                self._read_frame_id = frame_id
                ok, buffer = _cv2.imencode(".jpg", frame,
                                          [_cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    yield _boundary(buffer.tobytes())
                    continue

            time.sleep(0.01)


def _boundary(payload):
    return (b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            b"Content-Length: " + str(len(payload)).encode() + b"\r\n\r\n"
            + payload + b"\r\n")


BOUNDARY = "frame"


def _put_label(frame, text, origin, color, thickness=1):
    """Draw text with a filled background so it stays readable on any frame."""
    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)

    y = max(y, text_h + 6)
    cv2.rectangle(frame, (x, y - text_h - 6), (x + text_w + 6, y + baseline),
                  color, -1)
    cv2.putText(frame, text, (x + 3, y - 4), font, scale, (255, 255, 255),
                thickness, cv2.LINE_AA)


class CameraManager:
    """
    Process-wide singleton holding the one shared camera.

    Flask's debug reloader spawns two processes, so the manager is attached
    to the module rather than created per request.
    """

    _instance = None
    _instance_lock = threading.Lock()

    def __init__(self, engine=None, tracker=None, on_recognition=None,
                 session_id=None):
        self.engine = engine
        self.tracker = tracker
        self.on_recognition = on_recognition
        self.session_id = session_id
        self.camera = VideoCamera(engine, tracker, on_recognition, session_id)

    @classmethod
    def instance(cls, engine=None, tracker=None, on_recognition=None,
                 session_id=None):
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls(engine, tracker, on_recognition, session_id)
            else:
                if engine is not None:
                    cls._instance.engine = engine
                    cls._instance.camera.engine = engine
                if on_recognition is not None:
                    cls._instance.on_recognition = on_recognition
                    cls._instance.camera.on_recognition = on_recognition
                if session_id is not None:
                    cls._instance.session_id = session_id
                    cls._instance.camera.session_id = session_id
            return cls._instance

    def start(self):
        return self.camera.start()

    def stop(self):
        return self.camera.stop()

    @property
    def status(self):
        camera = self.camera
        return {
            "running": camera.is_running,
            "error": camera.error,
            "fps": round(camera.fps, 1),
            "frames": camera.frame_count,
            "uptime": round(time.time() - camera.started_at, 1)
            if camera.started_at else 0,
            "last_recognition": camera.last_recognition,
        }