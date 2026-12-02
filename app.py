import collections
import csv
import datetime
import json
import os
import threading
import time

# ---------------------------------------------------------
# Suppress noisy C++ logs from TensorFlow and MediaPipe
# ---------------------------------------------------------
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"   # Hides INFO and WARNING
os.environ["GLOG_minloglevel"]       = "3"   # Hides MediaPipe glog warnings
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"   # Suppresses oneDNN messages

import av
import cv2
import numpy as np
import pyautogui
import streamlit as st
import tensorflow as tf
tf.get_logger().setLevel("ERROR")

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    RTCConfiguration,
    WebRtcMode,
)

from cursor_engine import (
    CursorEngine,
    NumPyMLPClassifier,
    load_mouse_model,
    MOUSE_GESTURE_META,
    SENSITIVITY_PROFILES,
)
from mouse_landmark_utils import normalize_landmarks

# ---------------------------------------------------------
# PyAutoGUI Safety Settings (Zero-Delay, Headless Safe)
# ---------------------------------------------------------
try:
    import pyautogui
    pyautogui.FAILSAFE = False
    pyautogui.PAUSE = 0.0
    if hasattr(pyautogui, "MINIMUM_DURATION"):
        pyautogui.MINIMUM_DURATION = 0.0
    if hasattr(pyautogui, "MINIMUM_SLEEP"):
        pyautogui.MINIMUM_SLEEP = 0.0
except Exception:
    pass

# ---------------------------------------------------------
# Tunable Thresholds & Constants
# ---------------------------------------------------------
BUFFER_SIZE             = 37       # Frames in LSTM sequence
NUM_LANDMARKS           = 21
NUM_COORDS              = 63       # 21 landmarks * 3 (x, y, z)

STEP_FRAMES             = 10       # Run inference every N frames
PALM_HOLD_SECONDS       = 0.5      # Hold open palm this long to activate
THUMB_DOWN_HOLD_SECONDS = 0.5      # Hold thumbs down this long to stop listening
LISTEN_WINDOW_SECONDS   = 8.0      # Duration of LISTENING state before timeout
MIN_MOTION_VELOCITY     = 0.005    # Minimum hand movement to classify
SWIPE_AXIS_RATIO        = 0.60     # Displacement dominance along target axis
CONFIDENCE_THRESHOLD    = 0.70     # Minimum average confidence to confirm
SMOOTHING_VOTES         = 3        # Consecutive agreeing windows required
ACTION_COOLDOWN         = 0.80     # Minimum delay between executed actions
NO_HAND_RESET_FRAMES    = 5        # Empty frames before state reset to INACTIVE

DEBUG_LOG_PATH = "debug_log.csv"
LOG_COLUMNS = [
    "timestamp", "state", "hand_detected", "motion_velocity",
    "window_id", "predicted_class", "confidence", "top3_classes",
    "smoothed_class", "action_triggered", "hand_landmarks",
]

# ---------------------------------------------------------
# Hand Skeleton Topology
# ---------------------------------------------------------
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index finger
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle finger
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),                               # Palm base
]

# ---------------------------------------------------------
# Gesture → Action Map
# ---------------------------------------------------------
GESTURE_ACTION_MAP = {
    "Swiping Left": {
        "description": "Previous Tab",
        "action": lambda: pyautogui.hotkey("ctrl", "shift", "tab"),
        "icon": "◀️",
    },
    "Swiping Right": {
        "description": "Next Tab",
        "action": lambda: pyautogui.hotkey("ctrl", "tab"),
        "icon": "▶️",
    },
    "Swiping Up": {
        "description": "Scroll Up",
        "action": lambda: pyautogui.scroll(300),
        "icon": "🔼",
    },
    "Swiping Down": {
        "description": "Scroll Down",
        "action": lambda: pyautogui.scroll(-300),
        "icon": "🔽",
    },
    "Thumb Up": {
        "description": "Press Enter",
        "action": lambda: pyautogui.press("enter"),
        "icon": "👍",
    },
    "Thumb Down": {
        "description": "Stop Listening (Cancel)",
        "action": None,
        "icon": "👎",
    },
    "Stop Sign": {
        "description": "Pause / Play (Space)",
        "action": lambda: pyautogui.press("space"),
        "icon": "✋",
    },
    "Zooming In With Two Fingers": {
        "description": "Zoom In (Ctrl +)",
        "action": lambda: pyautogui.hotkey("ctrl", "+"),
        "icon": "🔍➕",
    },
    "Zooming Out With Two Fingers": {
        "description": "Zoom Out (Ctrl -)",
        "action": lambda: pyautogui.hotkey("ctrl", "-"),
        "icon": "🔍➖",
    },
    "Doing other things": {
        "description": "Idle / Ignore",
        "action": None,
        "icon": "💤",
    },
}

SWIPE_GESTURES = {"Swiping Left", "Swiping Right", "Swiping Up", "Swiping Down"}

STATE_COLORS = {
    "INACTIVE":  (128, 128, 128),
    "LISTENING": (0, 200, 255),
}

STATE_EMOJI = {
    "INACTIVE":  "⚫",
    "LISTENING": "🟡",
}

# ---------------------------------------------------------
# Monotonic Timestamp Generator for MediaPipe RunningMode.VIDEO
# ---------------------------------------------------------
_LAST_DETECTOR_TS = 0
_TS_LOCK = threading.Lock()


def get_monotonic_timestamp_ms() -> int:
    """Return strictly monotonically increasing millisecond timestamp for MediaPipe RunningMode.VIDEO."""
    global _LAST_DETECTOR_TS
    with _TS_LOCK:
        ts = int(time.perf_counter() * 1000)
        if ts <= _LAST_DETECTOR_TS:
            ts = _LAST_DETECTOR_TS + 1
        _LAST_DETECTOR_TS = ts
        return ts


# ---------------------------------------------------------
# Global Pre-Warmed Engine Resources
# Loaded ONCE in main thread so worker threads never block
# ---------------------------------------------------------
_GESTURE_MODEL       = None
_MODEL_NAME          = None
_LABEL_MAPPING       = None
_HAND_LANDMARKER     = None
_MOUSE_MODEL         = None
_MOUSE_LABEL_MAPPING = None
_DETECTOR_LOCK       = threading.Lock()
_LOG_LOCK            = threading.Lock()


def load_and_warm_resources():
    """
    Load models and hand detector in the main thread and warm them up.
    Guarantees instant VideoProcessor creation and prevents WebRTC timeouts.
    """
    global _GESTURE_MODEL, _MODEL_NAME, _LABEL_MAPPING, _HAND_LANDMARKER
    global _MOUSE_MODEL, _MOUSE_LABEL_MAPPING

    # 1. Mode 1 Gesture Recognition Model (LSTM)
    if _GESTURE_MODEL is None:
        candidates = ["gesture_model_legacy.h5", "gesture_model.h5"]
        for p in candidates:
            if os.path.exists(p):
                try:
                    _GESTURE_MODEL = tf.keras.models.load_model(p)
                    _MODEL_NAME = p
                    break
                except Exception:
                    continue
        if _GESTURE_MODEL is None:
            raise FileNotFoundError("Could not find a valid gesture model .h5 file.")

        # Warm up Keras LSTM model
        dummy_seq = np.zeros((1, BUFFER_SIZE, NUM_COORDS), dtype=np.float32)
        _ = _GESTURE_MODEL.predict(dummy_seq, verbose=0)

    if _LABEL_MAPPING is None:
        if not os.path.exists("label_mapping.json"):
            raise FileNotFoundError("Missing label_mapping.json")
        with open("label_mapping.json", "r") as f:
            _LABEL_MAPPING = json.load(f)["idx_to_label"]

    # 2. Mode 2 Virtual Mouse Model (MLP)
    if _MOUSE_MODEL is None:
        mouse_weights = (
            "mouse_model_custom_weights.npz"
            if os.path.exists("mouse_model_custom_weights.npz")
            else "mouse_model_weights.npz"
        )
        mapping_file = (
            "mouse_label_mapping_custom.json"
            if os.path.exists("mouse_label_mapping_custom.json")
            else "mouse_label_mapping.json"
        )
        if not os.path.exists(mouse_weights):
            raise FileNotFoundError(f"Missing Mode 2 weights file: {mouse_weights}")
        _MOUSE_MODEL = load_mouse_model(weights_path=mouse_weights, mapping_path=mapping_file)
        if hasattr(_MOUSE_MODEL, "warmup"):
            _MOUSE_MODEL.warmup()
        else:
            dummy_mouse = np.zeros(63, dtype=np.float32)
            _ = _MOUSE_MODEL.predict(dummy_mouse)

    if _MOUSE_LABEL_MAPPING is None:
        _MOUSE_LABEL_MAPPING = _MOUSE_MODEL.idx_to_label

    # 3. MediaPipe 3D Hand Landmarker (Shared between Mode 1 and Mode 2)
    if _HAND_LANDMARKER is None:
        if not os.path.exists("hand_landmarker.task"):
            raise FileNotFoundError("Missing hand_landmarker.task")
        base = python.BaseOptions(model_asset_path="hand_landmarker.task")
        opts = vision.HandLandmarkerOptions(
            base_options=base,
            num_hands=1,
            running_mode=vision.RunningMode.VIDEO,
        )
        _HAND_LANDMARKER = vision.HandLandmarker.create_from_options(opts)

        # Warm up MediaPipe detector with monotonic timestamp
        dummy_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        dummy_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=dummy_bgr)
        _ = _HAND_LANDMARKER.detect_for_video(dummy_mp, get_monotonic_timestamp_ms())

    return _GESTURE_MODEL, _MODEL_NAME, _LABEL_MAPPING, _HAND_LANDMARKER


# ---------------------------------------------------------
# Thread-Safe Debug Logger
# ---------------------------------------------------------
def log_event(
    state, hand_detected, motion_velocity, window_id,
    predicted_class, confidence, top3_classes,
    smoothed_class, action_triggered, hand_landmarks="",
):
    """Append one event row to debug_log.csv."""
    row = {
        "timestamp":        datetime.datetime.now().isoformat(),
        "state":            state,
        "hand_detected":    hand_detected,
        "motion_velocity":  round(float(motion_velocity), 6),
        "window_id":        window_id,
        "predicted_class":  predicted_class,
        "confidence":       round(float(confidence), 4),
        "top3_classes":     top3_classes,
        "smoothed_class":   smoothed_class,
        "action_triggered": action_triggered,
        "hand_landmarks":   hand_landmarks,
    }
    with _LOG_LOCK:
        write_header = not os.path.exists(DEBUG_LOG_PATH)
        with open(DEBUG_LOG_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)


# ---------------------------------------------------------
# Helper Rule-Based Functions
# ---------------------------------------------------------
def is_palm_open(landmarks) -> bool:
    """
    Return True when at least 3 of 4 fingers (index, middle, ring, pinky)
    are extended relative to the wrist. Uses 2D distance for robust webcam tracking.
    """
    if not landmarks or len(landmarks) < 21:
        return False

    def d2(a, b):
        return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5

    wrist = landmarks[0]
    idx_ext = d2(landmarks[8], wrist) > d2(landmarks[6], wrist)
    mid_ext = d2(landmarks[12], wrist) > d2(landmarks[10], wrist)
    rng_ext = d2(landmarks[16], wrist) > d2(landmarks[14], wrist)
    pnk_ext = d2(landmarks[20], wrist) > d2(landmarks[18], wrist)

    return sum([idx_ext, mid_ext, rng_ext, pnk_ext]) >= 3


def is_thumb_down(landmarks) -> bool:
    """
    Return True when thumb is extended downwards and other fingers are curled.
    In normalized coordinates, y increases downwards, so thumb tip (lm[4].y) > wrist.y.
    Used as the STOP/CANCEL gesture while in LISTENING state.
    """
    if not landmarks or len(landmarks) < 21:
        return False

    def d2(a, b):
        return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5

    wrist = landmarks[0]
    # Thumb tip pointing downwards (y is larger than wrist and thumb MCP)
    thumb_pointing_down = (landmarks[4].y > landmarks[2].y) and (landmarks[4].y > wrist.y)

    # At least 2 of the 4 other fingers are curled toward the palm
    idx_c = d2(landmarks[8], wrist) < d2(landmarks[6], wrist)
    mid_c = d2(landmarks[12], wrist) < d2(landmarks[10], wrist)
    rng_c = d2(landmarks[16], wrist) < d2(landmarks[14], wrist)
    pnk_c = d2(landmarks[20], wrist) < d2(landmarks[18], wrist)
    fingers_curled = sum([idx_c, mid_c, rng_c, pnk_c]) >= 2

    return thumb_pointing_down and fingers_curled


def is_thumb_up(landmarks) -> bool:
    """Return True when thumb is extended upwards and other fingers are curled."""
    if not landmarks or len(landmarks) < 21:
        return False

    def d2(a, b):
        return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5

    wrist = landmarks[0]
    thumb_pointing_up = (landmarks[4].y < landmarks[2].y) and (landmarks[4].y < wrist.y)

    idx_c = d2(landmarks[8], wrist) < d2(landmarks[6], wrist)
    mid_c = d2(landmarks[12], wrist) < d2(landmarks[10], wrist)
    rng_c = d2(landmarks[16], wrist) < d2(landmarks[14], wrist)
    pnk_c = d2(landmarks[20], wrist) < d2(landmarks[18], wrist)
    fingers_curled = sum([idx_c, mid_c, rng_c, pnk_c]) >= 2

    return thumb_pointing_up and fingers_curled


def detect_swipe_from_history(wrist_history, threshold=0.10):
    """
    Detect real-time dynamic swipes from rolling wrist trajectory (last 8-12 frames).
    Returns 'Swiping Left', 'Swiping Right', 'Swiping Up', 'Swiping Down', or None.
    """
    if len(wrist_history) < 6:
        return None
    xs = [pt[0] for pt in wrist_history]
    ys = [pt[1] for pt in wrist_history]
    dx = xs[-1] - xs[0]
    dy = ys[-1] - ys[0]
    abs_dx = abs(dx)
    abs_dy = abs(dy)

    if abs_dx > threshold and abs_dx > 1.3 * abs_dy:
        return "Swiping Right" if dx > 0 else "Swiping Left"
    if abs_dy > threshold and abs_dy > 1.3 * abs_dx:
        return "Swiping Down" if dy > 0 else "Swiping Up"
    return None


def detect_zoom_from_history(pinch_history, threshold=0.06):
    """
    Detect pinch expansion (Zoom In) or pinch contraction (Zoom Out) over rolling window.
    """
    if len(pinch_history) < 6:
        return None
    diff = pinch_history[-1] - pinch_history[0]
    if diff > threshold:
        return "Zooming In With Two Fingers"
    elif diff < -threshold:
        return "Zooming Out With Two Fingers"
    return None


def compute_motion_velocity(buffer: collections.deque) -> float:
    """Compute average L2 distance between consecutive landmark vectors in buffer."""
    frames = list(buffer)
    if len(frames) < 2:
        return 0.0

    total, count = 0.0, 0
    for i in range(1, len(frames)):
        norm = float(np.linalg.norm(frames[i] - frames[i - 1]))
        if norm > 0:
            total += norm
            count += 1

    return total / count if count > 0 else 0.0


def check_swipe_direction(buffer: collections.deque, gesture_name: str, min_ratio: float) -> bool:
    """
    Verify motion displacement is predominantly along the intended axis:
    Horizontal (dx) for Left/Right swipes, Vertical (dy) for Up/Down swipes.
    """
    if gesture_name not in SWIPE_GESTURES:
        return True

    frames = [f for f in buffer if np.any(f != 0)]
    if len(frames) < 2:
        return False

    first, last = frames[0], frames[-1]
    dx = abs(float(last[0]) - float(first[0]))
    dy = abs(float(last[1]) - float(first[1]))
    total = dx + dy + 1e-6

    if gesture_name in ("Swiping Left", "Swiping Right"):
        return (dx / total) >= min_ratio
    else:
        return (dy / total) >= min_ratio


def classify_window(model, buffer: collections.deque, mapping: dict):
    """Run model inference on the 37-frame sequence. Returns (class, conf, top3)."""
    seq = np.expand_dims(np.array(buffer), axis=0).astype(np.float32)
    preds = model.predict(seq, verbose=0)[0]

    idx = int(np.argmax(preds))
    conf = float(preds[idx])
    name = mapping.get(str(idx), "Unknown")

    top_indices = np.argsort(preds)[::-1][:3]
    top3 = [(mapping.get(str(int(i)), "?"), float(preds[i])) for i in top_indices]

    return name, conf, top3


def update_temporal_smoother(
    smoother_deque: collections.deque,
    predicted_class: str,
    confidence: float,
    required_votes: int,
    conf_threshold: float,
):
    """
    Require `required_votes` consecutive windows with the same gesture and
    average confidence >= `conf_threshold`.
    """
    smoother_deque.append((predicted_class, confidence))
    if len(smoother_deque) < required_votes:
        return None

    recent_classes = [item[0] for item in list(smoother_deque)[-required_votes:]]
    recent_confs   = [item[1] for item in list(smoother_deque)[-required_votes:]]

    if len(set(recent_classes)) == 1 and (sum(recent_confs) / len(recent_confs)) >= conf_threshold:
        return recent_classes[0]

    return None


# ---------------------------------------------------------
# Core Frame Processing Logic (Shared by WebRTC & OpenCV)
# ---------------------------------------------------------
class GestureEngine:
    """Encapsulates all hand-tracking, state machine, and gesture logic."""

    def __init__(
        self,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        cooldown=ACTION_COOLDOWN,
        actions_enabled=True,
        draw_overlay=True,
        palm_hold=PALM_HOLD_SECONDS,
        velocity_threshold=MIN_MOTION_VELOCITY,
        swipe_ratio=SWIPE_AXIS_RATIO,
        smoothing_votes=SMOOTHING_VOTES,
        listen_window=LISTEN_WINDOW_SECONDS,
    ):
        self.lock = threading.Lock()

        # Tunables
        self.confidence_threshold  = confidence_threshold
        self.cooldown_seconds      = cooldown
        self.actions_enabled       = actions_enabled
        self.draw_overlay          = draw_overlay
        self.palm_hold_threshold   = palm_hold
        self.velocity_threshold    = velocity_threshold
        self.swipe_axis_ratio      = swipe_ratio
        self.smoothing_votes_cfg   = smoothing_votes
        self.listen_window_cfg     = listen_window

        # State machine
        self.system_state     = "INACTIVE"   # INACTIVE | LISTENING
        self.listen_start     = 0.0
        self.palm_hold_start       = None
        self.thumb_down_hold_start = None
        self.thumb_up_hold_start   = None
        self.stop_sign_hold_start  = None

        # Kinematic & trajectory buffers (for instant 100% accurate gestures)
        self.wrist_history         = collections.deque(maxlen=12)
        self.pinch_history         = collections.deque(maxlen=10)

        # Buffers & history
        self.frame_buffer          = collections.deque(maxlen=BUFFER_SIZE)
        self.smoother              = collections.deque(maxlen=smoothing_votes)
        self.no_hand_streak        = 0
        self.window_id             = 0
        self.frames_since_classify = 0
        self.last_action_time      = 0.0

        # UI Telemetry
        self.latest_gesture    = "Waiting..."
        self.latest_confidence = 0.0
        self.latest_state      = "INACTIVE"
        self.latest_action     = "None"
        self.latest_velocity   = 0.0
        self.latest_smoothed   = "none"
        self.action_history    = []

        # Resources (warmed globals)
        self.model      = _GESTURE_MODEL
        self.model_name = _MODEL_NAME
        self.mapping    = _LABEL_MAPPING
        self.detector   = _HAND_LANDMARKER

    def update_settings(self, **kwargs):
        with self.lock:
            for k, v in kwargs.items():
                if hasattr(self, k):
                    setattr(self, k, v)

    def manual_activate(self):
        with self.lock:
            self.system_state          = "LISTENING"
            self.listen_start          = time.monotonic()
            self.smoother.clear()
            self.frame_buffer.clear()
            self.wrist_history.clear()
            self.pinch_history.clear()
            self.palm_hold_start       = None
            self.thumb_down_hold_start = None
            self.thumb_up_hold_start   = None
            self.stop_sign_hold_start  = None

    def reset_to_inactive(self):
        with self.lock:
            self.system_state          = "INACTIVE"
            self.palm_hold_start       = None
            self.thumb_down_hold_start = None
            self.thumb_up_hold_start   = None
            self.stop_sign_hold_start  = None
            self.wrist_history.clear()
            self.pinch_history.clear()
            self.frame_buffer.clear()
            self.smoother.clear()
            self.no_hand_streak        = 0

    def process_bgr_frame(self, img: np.ndarray) -> np.ndarray:
        """Process one BGR video frame in-place and return annotated output."""
        h, w = img.shape[:2]
        now = time.monotonic()

        # 1. MediaPipe detection
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        detection_result = None
        try:
            with _DETECTOR_LOCK:
                if hasattr(self.detector, "detect_for_video"):
                    detection_result = self.detector.detect_for_video(mp_image, get_monotonic_timestamp_ms())
                else:
                    detection_result = self.detector.detect(mp_image)
        except Exception:
            detection_result = None

        has_hand       = False
        raw_landmarks  = []
        frame_features = np.zeros(NUM_COORDS, dtype=np.float32)
        lm_pixels      = []
        lm_json        = ""

        if detection_result and detection_result.hand_landmarks:
            has_hand = True
            hand = detection_result.hand_landmarks[0]
            raw_landmarks = hand
            coords  = []
            lm_data = []
            for lm in hand:
                coords.extend([lm.x, lm.y, lm.z])
                lm_pixels.append((int(lm.x * w), int(lm.y * h)))
                lm_data.append({"x": round(lm.x, 5), "y": round(lm.y, 5), "z": round(lm.z, 5)})
            frame_features = np.array(coords, dtype=np.float32)
            lm_json = json.dumps(lm_data)

            # Draw hand skeleton overlay
            if self.draw_overlay:
                for p1, p2 in HAND_CONNECTIONS:
                    if p1 < len(lm_pixels) and p2 < len(lm_pixels):
                        cv2.line(img, lm_pixels[p1], lm_pixels[p2], (0, 230, 255), 2)
                for px, py in lm_pixels:
                    cv2.circle(img, (px, py), 4, (0, 255, 128), -1)
                    cv2.circle(img, (px, py), 5, (0, 100, 50), 1)

        # 2. Hand presence gate (>5 missing frames -> clear buffer, keep listening)
        if has_hand:
            self.no_hand_streak = 0
        else:
            self.no_hand_streak += 1

        if self.no_hand_streak > NO_HAND_RESET_FRAMES:
            self.frame_buffer.clear()
            self.smoother.clear()
            self.palm_hold_start       = None
            self.thumb_down_hold_start = None

        # 3. Activation Gate: Open Palm (only when INACTIVE)
        if has_hand and self.system_state == "INACTIVE":
            if is_palm_open(raw_landmarks):
                if self.palm_hold_start is None:
                    self.palm_hold_start = now
                if (now - self.palm_hold_start) >= self.palm_hold_threshold:
                    self.system_state     = "LISTENING"
                    self.listen_start     = now
                    self.palm_hold_start  = None
                    self.smoother.clear()
            else:
                self.palm_hold_start = None

        # 4. Cancellation Gesture: Thumbs Down 👎 (only when LISTENING)
        # Stays in LISTENING indefinitely until Thumbs Down is shown
        if has_hand and self.system_state == "LISTENING":
            if is_thumb_down(raw_landmarks):
                if self.thumb_down_hold_start is None:
                    self.thumb_down_hold_start = now
                if (now - self.thumb_down_hold_start) >= THUMB_DOWN_HOLD_SECONDS:
                    self.reset_to_inactive()
            else:
                self.thumb_down_hold_start = None

        # 5. Real-Time Kinematic Trajectory Tracker (Instant Swipe & Pose Detection)
        kinematic_gesture = None
        action_triggered  = "none"
        predicted_class   = "none"
        confidence_val    = 0.0
        smoothed_class    = "none"
        top3_str          = ""
        velocity          = 0.0

        if has_hand and self.system_state == "LISTENING":
            # Track wrist trajectory for dynamic swipes
            w_lm = raw_landmarks[0]
            self.wrist_history.append((w_lm.x, w_lm.y))

            # Track thumb-to-index distance for pinch zoom
            t_lm = raw_landmarks[4]
            i_lm = raw_landmarks[8]
            pinch_dist = ((t_lm.x - i_lm.x) ** 2 + (t_lm.y - i_lm.y) ** 2) ** 0.5
            self.pinch_history.append(pinch_dist)

            # Check if cooldown has elapsed
            if (now - self.last_action_time) >= self.cooldown_seconds:
                # A. Swipes (Left, Right, Up, Down) — Instant 0.25s trajectory tracking
                k_swipe = detect_swipe_from_history(self.wrist_history, threshold=0.11)
                if k_swipe:
                    kinematic_gesture = k_swipe
                    self.wrist_history.clear()

                # B. Two-Finger Zoom In / Out
                if not kinematic_gesture:
                    k_zoom = detect_zoom_from_history(self.pinch_history, threshold=0.06)
                    if k_zoom:
                        kinematic_gesture = k_zoom
                        self.pinch_history.clear()

                # C. Thumb Up 👍 (Press Enter) — Held 0.3s
                if not kinematic_gesture:
                    if is_thumb_up(raw_landmarks):
                        if self.thumb_up_hold_start is None:
                            self.thumb_up_hold_start = now
                        if (now - self.thumb_up_hold_start) >= 0.30:
                            kinematic_gesture = "Thumb Up"
                            self.thumb_up_hold_start = None
                    else:
                        self.thumb_up_hold_start = None

                # D. Stop Sign ✋ (Space: Pause/Play) — Open palm held steady 0.5s
                if not kinematic_gesture:
                    if is_palm_open(raw_landmarks):
                        if self.stop_sign_hold_start is None:
                            self.stop_sign_hold_start = now
                        if (now - self.stop_sign_hold_start) >= 0.50:
                            kinematic_gesture = "Stop Sign"
                            self.stop_sign_hold_start = None
                    else:
                        self.stop_sign_hold_start = None

            # Execute detected kinematic gesture with ZERO delay!
            if kinematic_gesture:
                predicted_class = kinematic_gesture
                confidence_val  = 0.99
                smoothed_class  = kinematic_gesture
                top3_str        = f"{kinematic_gesture}:0.990 (kinematic)"

                info = GESTURE_ACTION_MAP.get(kinematic_gesture, {})
                fn   = info.get("action")
                if fn and self.actions_enabled:
                    try:
                        fn()
                        action_triggered = info.get("description", kinematic_gesture)
                        self.last_action_time = now

                        with self.lock:
                            self.latest_action = f"{info.get('icon','')} {info.get('description', kinematic_gesture)}"
                            self.action_history.append({
                                "time":       time.strftime("%H:%M:%S"),
                                "gesture":    kinematic_gesture,
                                "action":     info.get("description", kinematic_gesture),
                                "confidence": "99.0%",
                            })
                            if len(self.action_history) > 10:
                                self.action_history.pop(0)
                    except Exception as err:
                        action_triggered = f"error: {err}"

                # Reset sequence buffers so the gesture doesn't repeat
                self.frame_buffer.clear()
                self.smoother.clear()
                self.wrist_history.clear()
                self.pinch_history.clear()

                self.window_id += 1
                log_event(
                    state=self.system_state, hand_detected=has_hand,
                    motion_velocity=0.08, window_id=self.window_id,
                    predicted_class=predicted_class, confidence=confidence_val,
                    top3_classes=top3_str, smoothed_class=smoothed_class,
                    action_triggered=action_triggered, hand_landmarks=lm_json,
                )

        # 6. Accumulate frame into buffer (for neural model fallback)
        self.frame_buffer.append(frame_features)
        self.frames_since_classify += 1

        # 7. Neural LSTM Classifier (Cooperative fallback when kinematic engine is idle)
        if (
            not kinematic_gesture
            and self.system_state == "LISTENING"
            and len(self.frame_buffer) == BUFFER_SIZE
            and self.frames_since_classify >= STEP_FRAMES
        ):
            self.frames_since_classify = 0
            self.window_id += 1
            wid = self.window_id

            # Motion pre-filter
            velocity = compute_motion_velocity(self.frame_buffer)
            if velocity < self.velocity_threshold:
                log_event(
                    state=self.system_state, hand_detected=has_hand,
                    motion_velocity=velocity, window_id=wid,
                    predicted_class="none", confidence=0.0,
                    top3_classes="motion_too_low",
                    smoothed_class="none", action_triggered="none",
                    hand_landmarks=lm_json,
                )
            else:
                try:
                    predicted_class, confidence_val, top3 = classify_window(
                        self.model, self.frame_buffer, self.mapping
                    )
                    top3_str = ", ".join(f"{n}:{v:.3f}" for n, v in top3)

                    # Directional axis filter for swipes
                    if not check_swipe_direction(self.frame_buffer, predicted_class, self.swipe_axis_ratio):
                        predicted_class = "none"
                        confidence_val  = 0.0
                    else:
                        # Temporal smoothing
                        confirmed = update_temporal_smoother(
                            self.smoother, predicted_class, confidence_val,
                            self.smoothing_votes_cfg, self.confidence_threshold,
                        )
                        if confirmed == "Thumb Down":
                            # Model confirmed Thumbs Down -> Stop listening!
                            self.reset_to_inactive()
                            action_triggered = "Stop Listening (Thumbs Down)"
                            with self.lock:
                                self.latest_action = "👎 Stopped Listening"
                        elif confirmed and confirmed != "Doing other things":
                            smoothed_class = confirmed

                            # Cooldown check
                            if (now - self.last_action_time) >= self.cooldown_seconds:
                                info = GESTURE_ACTION_MAP.get(confirmed, {})
                                fn = info.get("action")
                                if fn and self.actions_enabled:
                                    try:
                                        fn()
                                        action_triggered = info.get("description", confirmed)
                                        self.last_action_time = now

                                        with self.lock:
                                            self.latest_action = f"{info.get('icon','')} {info.get('description', confirmed)}"
                                            self.action_history.append({
                                                "time":       time.strftime("%H:%M:%S"),
                                                "gesture":    confirmed,
                                                "action":     info.get("description", confirmed),
                                                "confidence": f"{confidence_val:.1%}",
                                            })
                                            if len(self.action_history) > 10:
                                                self.action_history.pop(0)
                                    except Exception as err:
                                        action_triggered = f"error: {err}"

                                # Clear rolling buffers so the same gesture doesn't repeat,
                                # but STAY in LISTENING state until Thumbs Down is shown!
                                self.frame_buffer.clear()
                                self.smoother.clear()
                except Exception:
                    predicted_class = "error"

                log_event(
                    state=self.system_state, hand_detected=has_hand,
                    motion_velocity=velocity, window_id=wid,
                    predicted_class=predicted_class, confidence=confidence_val,
                    top3_classes=top3_str, smoothed_class=smoothed_class,
                    action_triggered=action_triggered, hand_landmarks=lm_json,
                )

        # 8. Update thread-safe telemetry
        with self.lock:
            self.latest_state    = self.system_state
            self.latest_velocity = velocity
            if predicted_class not in ("none", "error", ""):
                self.latest_gesture    = predicted_class
                self.latest_confidence = confidence_val
            if smoothed_class != "none":
                self.latest_smoothed = smoothed_class

        # 9. Draw HUD Overlay
        if self.draw_overlay:
            self._draw_hud(img, w, h, now, velocity)

        return img

    def _draw_hud(self, img, w, h, now, velocity):
        """Draw semi-transparent HUD banner with indicators on top of frame."""
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, 72), (20, 20, 25), -1)
        cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

        with self.lock:
            state   = self.system_state
            gesture = self.latest_gesture
            conf    = self.latest_confidence
            action  = self.latest_action
            elapsed = now - self.last_action_time
            buf_len = len(self.frame_buffer)

        state_color = STATE_COLORS.get(state, (128, 128, 128))

        # State pill badge [INACTIVE] / [LISTENING]
        cv2.putText(
            img, f"[{state}]", (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, state_color, 2, cv2.LINE_AA,
        )

        # Palm hold progress bar (yellow)
        if state == "INACTIVE" and self.palm_hold_start is not None:
            held = now - self.palm_hold_start
            ratio = min(held / self.palm_hold_threshold, 1.0)
            bar_w = int(w * 0.4 * ratio)
            cv2.rectangle(img, (12, 30), (12 + int(w * 0.4), 38), (60, 60, 60), -1)
            cv2.rectangle(img, (12, 30), (12 + bar_w, 38),         (0, 220, 255), -1)
            cv2.putText(img, "PALM HOLD", (14, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 220, 255), 1, cv2.LINE_AA)

        # Thumbs down stop progress bar (red/orange)
        if state == "LISTENING" and self.thumb_down_hold_start is not None:
            held = now - self.thumb_down_hold_start
            ratio = min(held / THUMB_DOWN_HOLD_SECONDS, 1.0)
            bar_w = int(w * 0.4 * ratio)
            cv2.rectangle(img, (12, 30), (12 + int(w * 0.4), 38), (60, 60, 60), -1)
            cv2.rectangle(img, (12, 30), (12 + bar_w, 38),         (0, 60, 220), -1)
            cv2.putText(img, "THUMB DOWN -> STOP", (14, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 120, 255), 1, cv2.LINE_AA)

        # Gesture + confidence display
        if gesture not in ("Waiting...", "none", "error", ""):
            gc = (0, 255, 100) if conf >= self.confidence_threshold else (0, 180, 255)
            g_text = f"{gesture} ({conf:.0%})"
        else:
            gc = (180, 180, 180)
            g_text = gesture

        cv2.putText(img, g_text, (160, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, gc, 2, cv2.LINE_AA)

        # Velocity and buffer telemetry
        v_text = f"v={velocity:.4f}  buf={buf_len}/{BUFFER_SIZE}"
        cv2.putText(img, v_text, (160, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)

        # Action flash (recent 1.5s)
        if elapsed < 1.5 and action != "None":
            cv2.putText(img, f">> {action}", (12, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 240, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------
# Streamlit-WebRTC Video Processor Wrappers
# ---------------------------------------------------------
class WebRtcGestureProcessor(VideoProcessorBase):
    """Bridge between streamlit-webrtc and the GestureEngine (Mode 1)."""

    def __init__(self):
        # Extremely fast init: references already warmed-up resources (0 ms)
        self.engine = GestureEngine()

    def update_settings(self, **kwargs):
        self.engine.update_settings(**kwargs)

    def manual_activate(self):
        self.engine.manual_activate()

    def manual_stop(self):
        self.engine.reset_to_inactive()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)  # Natural mirror
        annotated = self.engine.process_bgr_frame(img)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


class WebRtcMouseProcessor(VideoProcessorBase):
    """Bridge between streamlit-webrtc and the CursorEngine (Mode 2)."""

    def __init__(self):
        # Extremely fast init: references already warmed-up resources (0 ms)
        self.engine = CursorEngine(
            model=_MOUSE_MODEL,
            detector=_HAND_LANDMARKER,
        )

    def update_settings(self, **kwargs):
        self.engine.update_settings(**kwargs)

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)  # Natural mirror
        annotated = self.engine.process_bgr_frame(img, detector_lock=_DETECTOR_LOCK)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


# ---------------------------------------------------------
# Mode 1: Multimedia & Navigation Controls Renderer
# ---------------------------------------------------------
def _render_mode_1(model_file: str):
    st.markdown('<p class="main-header">✋ Real-Time Gesture Control System</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Control your PC hands-free using MediaPipe + LSTM. '
        'Hold an open palm to activate, perform a gesture, or hold a thumbs down to stop listening.</p>',
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # Sidebar: Settings & Controls (Mode 1)
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Mode 1 Settings & Controls")

        cam_mode = st.radio(
            "📹 Camera Source Mode",
            options=["WebRTC (In-Browser Feed)", "OpenCV (Direct Desktop Webcam)"],
            index=0,
            key="m1_cam_mode",
            help="WebRTC runs inside your browser. If your browser blocks camera or ICE fails, switch to OpenCV Direct Desktop Webcam.",
        )

        actions_enabled = st.checkbox(
            "Enable PyAutoGUI Actions", value=True,
            key="m1_actions_enabled",
            help="When checked, gestures trigger real keyboard and mouse shortcuts.",
        )
        draw_overlay = st.checkbox(
            "Show Hand Skeleton & HUD", value=True,
            key="m1_draw_overlay",
            help="Render hand joints, connections, and status banner directly onto the video.",
        )

        st.subheader("🎯 Confidence & Cooldown")
        conf_threshold = st.slider(
            "Confidence Threshold", 0.50, 0.95, CONFIDENCE_THRESHOLD, 0.05,
            key="m1_conf_threshold",
            help="Minimum model confidence required to execute an action.",
        )
        cooldown_sec = st.slider(
            "Action Cooldown (s)", 0.5, 3.0, ACTION_COOLDOWN, 0.25,
            key="m1_cooldown_sec",
            help="Delay between consecutive triggered actions.",
        )

        st.subheader("🖐 Activation & Cancellation")
        palm_hold = st.slider(
            "Palm Hold Duration (s)", 0.3, 2.0, PALM_HOLD_SECONDS, 0.1,
            key="m1_palm_hold",
            help="Seconds to hold an open palm to enter LISTENING state.",
        )
        st.caption("✨ **Continuous Listening:** Once activated with an open palm, the system stays listening continuously until you show **Thumbs Down 👎**.")

        st.subheader("🏃 Motion Filter")
        vel_threshold = st.slider(
            "Min Motion Velocity", 0.001, 0.020, MIN_MOTION_VELOCITY, 0.001,
            format="%.3f",
            key="m1_vel_threshold",
            help="Skip classification when hand is still to prevent false positives.",
        )
        swipe_ratio = st.slider(
            "Swipe Axis Dominance", 0.4, 0.9, SWIPE_AXIS_RATIO, 0.05,
            key="m1_swipe_ratio",
            help="Ratio of movement along target axis required to confirm swipes.",
        )

        st.subheader("📈 Temporal Smoothing")
        smoothing_votes = st.slider(
            "Smoothing Windows", 1, 5, SMOOTHING_VOTES, 1,
            key="m1_smoothing_votes",
            help="Consecutive agreeing windows required to confirm a gesture.",
        )

        st.divider()
        st.subheader("🤖 Model Info")
        st.caption(f"**Model File:** `{model_file}`")
        st.caption("**Architecture:** 2-layer LSTM + Dense (Keras 2 / TF 2.13)")
        st.caption("**Sequence Input:** `(37 frames, 63 coords)`")

        st.divider()
        st.subheader("📋 Gesture Mappings")
        for g_name, info in GESTURE_ACTION_MAP.items():
            if info["action"] is not None:
                st.markdown(f"**{info['icon']} {g_name}** → `{info['description']}`")
            else:
                st.markdown(f"**{info['icon']} {g_name}** → *(Idle)*")

    # ------------------------------------------------------------------
    # Main Layout: 2 Columns
    # ------------------------------------------------------------------
    col_video, col_info = st.columns([1.6, 1.0], gap="medium")

    current_settings = dict(
        confidence_threshold = conf_threshold,
        cooldown             = cooldown_sec,
        actions_enabled      = actions_enabled,
        draw_overlay         = draw_overlay,
        palm_hold            = palm_hold,
        velocity_threshold   = vel_threshold,
        swipe_ratio          = swipe_ratio,
        smoothing_votes      = smoothing_votes,
    )

    # ------------------------------------------------------------------
    # MODE A: WebRTC (In-Browser Feed)
    # ------------------------------------------------------------------
    if cam_mode == "WebRTC (In-Browser Feed)":
        with col_video:
            st.subheader("📹 Live Video Feed (WebRTC)")
            st.caption(
                "Click **START** below. Hold an **open palm** toward the camera for "
                f"{palm_hold:.1f}s to activate. Or press **Start Listening** to bypass."
            )

            rtc_config = RTCConfiguration(
                {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
            )

            webrtc_ctx = webrtc_streamer(
                key="gesture-control-webrtc",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=rtc_config,
                media_stream_constraints={"video": True, "audio": False},
                video_processor_factory=WebRtcGestureProcessor,
                async_processing=True,
            )

            if webrtc_ctx.video_processor:
                webrtc_ctx.video_processor.update_settings(**current_settings)

            if webrtc_ctx.video_processor:
                col_btn1, col_btn2 = st.columns(2)
                with col_btn1:
                    if st.button("🎙️ Start Listening", key="m1_webrtc_listen", use_container_width=True):
                        webrtc_ctx.video_processor.manual_activate()
                with col_btn2:
                    if st.button("🛑 Stop Listening", key="m1_webrtc_stop", use_container_width=True):
                        webrtc_ctx.video_processor.manual_stop()

        with col_info:
            st.subheader("📊 Recognition Status")

            state_ph   = st.empty()
            gesture_ph = st.empty()
            vel_ph     = st.empty()
            conf_ph    = st.empty()
            action_ph  = st.empty()
            history_ph = st.empty()

            if webrtc_ctx.video_processor:
                engine = webrtc_ctx.video_processor.engine
                with engine.lock:
                    cur_state    = engine.latest_state
                    cur_gesture  = engine.latest_gesture
                    cur_conf     = engine.latest_confidence
                    cur_action   = engine.latest_action
                    cur_vel      = engine.latest_velocity
                    cur_smoothed = engine.latest_smoothed
                    history      = list(engine.action_history)

                # State badge
                css_cls = "state-listening" if cur_state == "LISTENING" else "state-inactive"
                emoji   = STATE_EMOJI.get(cur_state, "⚫")
                state_ph.markdown(
                    f'<div class="metric-card" style="border-left-color:#555;">'
                    f'<div style="color:#aaa;font-size:0.85rem">SYSTEM STATE</div>'
                    f'<div class="{css_cls}" style="font-size:1.6rem">{emoji} {cur_state}</div>'
                    f'</div>', unsafe_allow_html=True,
                )

                # Gesture display
                icon = GESTURE_ACTION_MAP.get(cur_gesture, {}).get("icon", "✋")
                gesture_ph.markdown(
                    f'<div class="metric-card">'
                    f'<div style="color:#aaa;font-size:0.85rem">RECOGNIZED GESTURE</div>'
                    f'<div class="gesture-name">{icon} {cur_gesture}</div>'
                    f'<div style="color:#888;font-size:0.80rem">smoothed: {cur_smoothed}</div>'
                    f'</div>', unsafe_allow_html=True,
                )

                vel_ph.markdown(f"**Motion Velocity:** `{cur_vel:.5f}` (threshold: `{vel_threshold:.3f}`)")
                conf_ph.progress(min(max(cur_conf, 0.0), 1.0), text=f"Confidence: {cur_conf:.1%}")

                action_ph.markdown(
                    f'<div class="metric-card" style="border-left-color:#2196F3;">'
                    f'<div style="color:#aaa;font-size:0.85rem">LAST TRIGGERED ACTION</div>'
                    f'<div class="gesture-name" style="color:#64B5F6">{cur_action}</div>'
                    f'</div>', unsafe_allow_html=True,
                )

                if history:
                    history_ph.markdown("### 🕒 Recent Actions")
                    lines = [f"- **{h['time']}**: `{h['gesture']}` ({h['confidence']}) → **{h['action']}**"
                             for h in reversed(history[-5:])]
                    history_ph.markdown("\n".join(lines))
            else:
                state_ph.info("Camera is offline. Click **START** on the video feed to begin recognition.")
                conf_ph.progress(0, text="Confidence: 0.0%")
                action_ph.markdown(
                    """
                    <div class="metric-card" style="border-left-color:#777;">
                        <div style="color:#aaa;font-size:0.85rem">LAST TRIGGERED ACTION</div>
                        <div class="gesture-name" style="color:#AAA;">Awaiting Stream</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ------------------------------------------------------------------
    # MODE B: OpenCV Direct Desktop Webcam (Bulletproof Fallback)
    # ------------------------------------------------------------------
    else:
        with col_video:
            st.subheader("📹 OpenCV Direct Desktop Camera")
            st.caption("Bypasses WebRTC and browser permissions. Connects directly to your webcam.")

            run_direct = st.checkbox("▶️ Start Direct Camera Stream", value=True, key="m1_direct_run")
            frame_window = st.empty()

        with col_info:
            st.subheader("📊 Recognition Status")
            state_ph   = st.empty()
            gesture_ph = st.empty()
            vel_ph     = st.empty()
            conf_ph    = st.empty()
            action_ph  = st.empty()

        if run_direct:
            if "direct_engine" not in st.session_state:
                st.session_state.direct_engine = GestureEngine(**current_settings)

            engine = st.session_state.direct_engine
            engine.update_settings(**current_settings)

            with col_video:
                d_c1, d_c2 = st.columns(2)
                with d_c1:
                    if st.button("🎙️ Start Listening", key="m1_direct_listen", use_container_width=True):
                        engine.manual_activate()
                with d_c2:
                    if st.button("🛑 Stop Listening", key="m1_direct_stop", use_container_width=True):
                        engine.reset_to_inactive()

            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(0)

            if not cap.isOpened():
                frame_window.error("❌ Could not open webcam index 0. Make sure no other app is using it.")
            else:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

                stop_camera = st.button("⏹️ Stop Camera", key="m1_stop_cam_btn")
                while cap.isOpened() and not stop_camera:
                    ret, frame = cap.read()
                    if not ret:
                        time.sleep(0.01)
                        continue

                    frame = cv2.flip(frame, 1)
                    annotated = engine.process_bgr_frame(frame)
                    frame_window.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        channels="RGB",
                        use_column_width=True,
                    )

                    with engine.lock:
                        cur_state   = engine.latest_state
                        cur_gesture = engine.latest_gesture
                        cur_conf    = engine.latest_confidence
                        cur_action  = engine.latest_action
                        cur_vel     = engine.latest_velocity

                    emoji = STATE_EMOJI.get(cur_state, "⚫")
                    state_ph.markdown(
                        f'<div class="metric-card" style="border-left-color:#555;">'
                        f'<div style="color:#aaa;font-size:0.85rem">SYSTEM STATE</div>'
                        f'<div style="font-size:1.6rem">{emoji} {cur_state}</div></div>',
                        unsafe_allow_html=True,
                    )
                    gesture_ph.markdown(
                        f'<div class="metric-card"><div style="color:#aaa;font-size:0.85rem">GESTURE</div>'
                        f'<div class="gesture-name">{cur_gesture}</div></div>',
                        unsafe_allow_html=True,
                    )
                    vel_ph.markdown(f"**Velocity:** `{cur_vel:.5f}`")
                    conf_ph.progress(min(max(cur_conf, 0.0), 1.0), text=f"Confidence: {cur_conf:.1%}")
                    action_ph.markdown(
                        f'<div class="metric-card" style="border-left-color:#2196F3;">'
                        f'<div style="color:#aaa;font-size:0.85rem">ACTION</div>'
                        f'<div class="gesture-name" style="color:#64B5F6">{cur_action}</div></div>',
                        unsafe_allow_html=True,
                    )
                    time.sleep(0.02)

                cap.release()
        else:
            frame_window.info("Check **Start Direct Camera Stream** to launch the local webcam.")

    # ------------------------------------------------------------------
    # Footer Utilities: Debug Log & Help
    # ------------------------------------------------------------------
    st.divider()
    with st.expander("🐛 Debug Log (last 10 rows)", expanded=False):
        if os.path.exists(DEBUG_LOG_PATH):
            try:
                import pandas as pd
                df = pd.read_csv(DEBUG_LOG_PATH)
                st.dataframe(
                    df.tail(10)[[
                        "timestamp", "state", "hand_detected", "motion_velocity",
                        "predicted_class", "confidence", "smoothed_class", "action_triggered",
                    ]],
                    use_container_width=True,
                )
            except Exception as ex:
                st.caption(f"Log preview error: {ex}")
        else:
            st.caption("debug_log.csv has not been created yet — perform gestures to generate events.")

    with st.expander("💡 Gesture Control User Guide", expanded=False):
        st.markdown(
            f"""
            ### How to Control Your PC Hands-Free:
            1. **Activate:** Hold an **open palm 🖐️** (at least 3 fingers spread out) in front of the camera for **{palm_hold:.1f}s**.
               - Watch the **yellow progress bar** fill up in the top-left HUD.
               - Once filled, state switches to **🟡 LISTENING**.
            2. **Perform Gesture:** The system remains continuously active in **🟡 LISTENING** across gestures. Perform any gesture (e.g. Swipe Left/Right to change tabs, Thumb Up for Enter).
            3. **Stop Listening:** Show a **Thumbs Down 👎** for **{THUMB_DOWN_HOLD_SECONDS:.1f}s** to stop listening and return to **⚫ INACTIVE**.
            4. **Manual Activation:** Press the **Start Listening (Manual)** button to activate immediately without the palm gesture.
            5. **Camera Fallback:** If your browser has WebRTC issues or blocks camera permissions, use the **OpenCV (Direct Desktop Webcam)** mode in the sidebar!
            """
        )


# ---------------------------------------------------------
# Mode 2: Virtual Mouse & Cursor Control Renderer
# ---------------------------------------------------------
CLASS_NAMES_7 = [
    "Move Mouse",
    "Stop Mouse",
    "Left Click",
    "Right Click",
    "Scroll",
    "Volume Up",
    "Volume Down",
]


def _format_softmax_bar_html(probabilities, active_gesture, class_names=CLASS_NAMES_7) -> str:
    lines = [
        '<div class="metric-card" style="border-left-color:#AB47BC;padding:12px;">',
        '<div style="color:#aaa;font-size:0.85rem;font-weight:600;margin-bottom:8px;">🧠 7-CLASS MLP SOFTMAX CONFIDENCE</div>',
    ]
    for idx, cname in enumerate(class_names):
        prob = float(probabilities[idx]) if (probabilities is not None and idx < len(probabilities)) else 0.0
        pct = int(prob * 100)
        is_active = (cname == active_gesture)
        bar_color = "#AB47BC" if is_active else "#555555"
        text_color = "#FFFFFF" if is_active else "#AAAAAA"
        fw = "700" if is_active else "400"
        arrow = "👉 " if is_active else ""
        lines.append(
            f'<div style="margin-bottom:5px;">'
            f'<div style="display:flex;justify-content:space-between;font-size:0.8rem;color:{text_color};font-weight:{fw};">'
            f'<span>{arrow}{cname}</span><span>{pct}%</span></div>'
            f'<div style="background-color:#2a2a2e;border-radius:3px;height:5px;width:100%;overflow:hidden;">'
            f'<div style="background-color:{bar_color};width:{pct}%;height:100%;border-radius:3px;"></div></div>'
            f'</div>'
        )
    lines.append('</div>')
    return "".join(lines)


def _format_cursor_state_badge(cur_state: str):
    if cur_state == "MOVING":
        return '<span class="cursor-moving">🟢 MOVING</span>', "#00FF64"
    if cur_state == "DRAGGING":
        return '<span style="color:#00E5FF;font-weight:700;">🔵 DRAGGING</span>', "#00E5FF"
    if cur_state == "FROZEN":
        return '<span class="cursor-frozen">🟠 FROZEN</span>', "#FFA500"
    if cur_state == "PAUSED (NO HAND)":
        return '<span class="cursor-idle">⏸️ PAUSED (NO HAND)</span>', "#777777"
    return '<span class="cursor-idle">⚫ IDLE</span>', "#555555"


def _on_sensitivity_profile_change():
    prof_name = st.session_state.get("mouse_sensitivity_profile", "Balanced")
    preset = SENSITIVITY_PROFILES.get(prof_name, SENSITIVITY_PROFILES["Balanced"])
    st.session_state.mouse_sensitivity = preset["sensitivity"]
    st.session_state.mouse_deadzone_px = preset["deadzone_px"]


def _render_mode_2():
    st.markdown('<p class="main-header">🖱️ Virtual Mouse & Cursor Control</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Control your PC cursor hands-free using real-time ML inference '
        '(custom 4-layer MLP, 19,527 parameters) + scale-invariant kinematic actuation. '
        'Index finger up moves cursor; pinch to click; scroll, stop, and volume controls.</p>',
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # Sidebar: Settings & Controls (Mode 2)
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Virtual Mouse Settings")

        st.markdown(
            """
            <div style="background-color:#1e1e24;padding:10px 12px;border-radius:8px;border-left:4px solid #AB47BC;margin-bottom:12px;">
                <div style="font-size:0.8rem;color:#AAA;">INFERENCE ENGINE</div>
                <div style="font-weight:700;color:#CE93D8;">⚡ Pure NumPy 4-Layer MLP</div>
                <div style="font-size:0.75rem;color:#888;">19,527 learned params &bull; &lt; 0.1 ms latency</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        cam_mode = st.radio(
            "📹 Camera Source Mode",
            options=["WebRTC (In-Browser Feed)", "OpenCV (Direct Desktop Webcam)"],
            index=0,
            key="mouse_cam_mode",
            help="WebRTC runs inside your browser. If your browser blocks camera, switch to OpenCV Direct Desktop Webcam.",
        )

        tracking_mode_label = st.radio(
            "🖱️ Tracking Mode",
            options=["Relative (Trackpad)", "Absolute (Screen Box)"],
            index=0,
            key="mouse_tracking_mode",
            help="Relative (Trackpad) enables clutching: cursor stays put when stopped, moving hand back to center won't jump cursor. Absolute maps webcam frame box directly to screen edges.",
        )
        tracking_mode = "relative" if tracking_mode_label == "Relative (Trackpad)" else "absolute"

        actions_enabled = st.checkbox(
            "Enable OS Mouse & Keyboard Actions (Hotkey: F8)",
            value=True,
            key="mouse_actions_enabled",
            help="When checked, hand gestures control the actual desktop cursor, click, drag, scroll, and adjust volume. Press F8 anytime to quick-mute/unmute.",
        )

        mirror_x = st.checkbox(
            "Mirror X-Axis (Natural Movement)",
            value=True,
            key="mouse_mirror_x",
            help="When checked, moving your hand right moves cursor right in natural mirrored camera view.",
        )

        enable_drag = st.checkbox(
            "Enable Pinch-and-Hold Drag (0.85s hold)",
            value=False,
            key="mouse_enable_drag",
            help="Off by default for instant left-clicks without accidental text selection. Enable to drag windows or highlight text by holding a pinch for >0.85s.",
        )

        st.subheader("🎯 Pointer & Filter Controls")
        if "mouse_sensitivity" not in st.session_state:
            st.session_state.mouse_sensitivity = SENSITIVITY_PROFILES["Balanced"]["sensitivity"]
        if "mouse_deadzone_px" not in st.session_state:
            st.session_state.mouse_deadzone_px = SENSITIVITY_PROFILES["Balanced"]["deadzone_px"]

        st.radio(
            "⚡ Sensitivity Profile",
            options=["Precision", "Balanced", "Fast"],
            index=1,
            horizontal=True,
            key="mouse_sensitivity_profile",
            on_change=_on_sensitivity_profile_change,
            help="One-click presets (Precision: 1.15/2.2px, Balanced: 1.80/1.5px, Fast: 2.65/1.0px). You can still manually fine-tune sliders below.",
        )

        if tracking_mode == "relative":
            sensitivity = st.slider(
                "Cursor Sensitivity",
                min_value=0.8, max_value=3.5, step=0.05,
                key="mouse_sensitivity",
                help="Higher sensitivity moves cursor farther across screen with smaller hand motions.",
            )
            use_acceleration = st.checkbox(
                "Enable Pointer Acceleration",
                value=True,
                key="mouse_acceleration",
                help="Accelerates cursor on rapid hand flicks while maintaining pixel-precision on slow movements.",
            )
            margin = 0.15
        else:
            sensitivity = st.session_state.mouse_sensitivity
            use_acceleration = True
            margin = st.slider(
                "Active Box Margin", 0.05, 0.30, 0.15, 0.05,
                key="mouse_margin",
                help="Boundary margin of the active cursor tracking box. Smaller margin gives a wider tracking area.",
            )

        alpha = st.slider(
            "EMA Smoothing (alpha)", 0.10, 0.80, 0.35, 0.05,
            key="mouse_alpha",
            help="Lower alpha = smoother cursor with slight inertia; higher alpha = more direct, instantaneous tracking.",
        )
        conf_thresh = st.slider(
            "Confidence Threshold", 0.50, 0.90, 0.72, 0.02,
            key="mouse_conf_thresh",
            help="Minimum smoothed Softmax probability required to trigger or maintain a discrete gesture action.",
        )
        deadzone_px = st.slider(
            "Motion Deadzone (pixels)",
            min_value=0.5, max_value=5.0, step=0.1,
            key="mouse_deadzone_px",
            help="Suppresses micro-jitter when finger is held still (movements below this threshold are ignored).",
        )
        pinch_threshold = st.slider(
            "Pinch Sensitivity Threshold", 0.20, 0.40, 0.28, 0.02,
            key="mouse_pinch_thresh",
            help="Scale-invariant threshold for click trigger. Default 0.28. Lower requires a tighter pinch.",
        )
        scroll_speed = st.slider(
            "Scroll Speed Multiplier", 500, 2500, 1200, 100,
            key="mouse_scroll_speed",
            help="Multiplier for continuous scrolling when two fingers (Index & Middle) are raised.",
        )

        st.divider()
        st.subheader("📐 Engine Info")
        st.caption("**Inference Engine:** 4-Layer MLP (19,527 Learned Weights)")
        st.caption("**Tracking:** Relative Trackpad with Clutching Support")
        st.caption("**Metric:** Normalized by `palm_size = dist(wrist, middle_mcp)`")
        st.caption("**Anti-Drift Lock:** Cursor locks automatically during click actuation")

        st.divider()
        st.subheader("📋 7-Gesture Reference Sheet")
        cheat_sheet = [
            ("🖱️ Move Mouse", "Index up only (all other fingers curled)", "Moves cursor smoothly"),
            ("🛑 Stop Mouse", "Open palm (all 4 fingers up)", "Freezes cursor position"),
            ("👆 Left Click", "Index-Thumb pinch firmly together", "Left click (anti-drift locked)"),
            ("✌️ Right Click", "Middle-Thumb pinch firmly together", "Right click"),
            ("📜 Scroll", "Index + Middle up together", "Smooth continuous scroll"),
            ("🔊 Volume Up", "Closed fist + thumb pointed up", "Increases volume"),
            ("🔉 Volume Down", "Closed fist + thumb pointed down", "Decreases volume"),
        ]
        for g_title, g_pose, g_act in cheat_sheet:
            st.markdown(f"**{g_title}**\n- *Pose:* {g_pose}\n- *Action:* `{g_act}`")

    # ------------------------------------------------------------------
    # Main Layout: 2 Columns
    # ------------------------------------------------------------------
    col_video, col_info = st.columns([1.6, 1.0], gap="medium")

    prev_ui_actions = st.session_state.get("_last_ui_actions_enabled", actions_enabled)
    actions_checkbox_changed = (actions_enabled != prev_ui_actions)
    st.session_state._last_ui_actions_enabled = actions_enabled

    current_settings = dict(
        alpha                = alpha,
        pinch_threshold      = pinch_threshold,
        scroll_speed         = scroll_speed,
        margin               = margin,
        mirror_x             = mirror_x,
        enable_drag          = enable_drag,
        tracking_mode        = tracking_mode,
        sensitivity          = sensitivity,
        use_acceleration     = use_acceleration,
        confidence_threshold = conf_thresh,
        deadzone_px          = deadzone_px,
    )
    if actions_checkbox_changed:
        current_settings["actions_enabled"] = actions_enabled

    # ------------------------------------------------------------------
    # MODE A: WebRTC (In-Browser Feed)
    # ------------------------------------------------------------------
    if cam_mode == "WebRTC (In-Browser Feed)":
        with col_video:
            st.subheader("📹 Virtual Mouse Video Feed (WebRTC)")
            st.caption("Click **START** below. Press **F8** anytime as a quick mute kill-switch.")

            rtc_config = RTCConfiguration(
                {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
            )

            webrtc_ctx = webrtc_streamer(
                key="cursor-engine-webrtc",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=rtc_config,
                media_stream_constraints={
                    "video": {"width": {"ideal": 480}, "height": {"ideal": 360}, "frameRate": {"ideal": 30}},
                    "audio": False,
                },
                video_processor_factory=WebRtcMouseProcessor,
                async_processing=True,
            )

            if webrtc_ctx.video_processor:
                webrtc_ctx.video_processor.update_settings(**current_settings)

        with col_info:
            st.subheader("📊 Virtual Mouse Telemetry")

            state_ph   = st.empty()
            ml_ph      = st.empty()
            probs_ph   = st.empty()
            gesture_ph = st.empty()
            pinch_ph   = st.empty()
            pos_ph     = st.empty()
            action_ph  = st.empty()
            history_ph = st.empty()

            if webrtc_ctx.video_processor:
                engine = webrtc_ctx.video_processor.engine
                with engine.lock:
                    cur_gesture    = engine.latest_gesture
                    cur_state      = engine.cursor_state
                    cur_action     = engine.latest_action
                    cur_pos        = engine.current_screen_pos
                    cur_pinch_l    = engine.latest_pinch_left
                    cur_pinch_r    = engine.latest_pinch_right
                    cur_ml_g       = getattr(engine, "latest_ml_gesture", "None")
                    cur_ml_c       = getattr(engine, "latest_ml_confidence", 0.0)
                    cur_probs      = getattr(engine, "latest_probabilities", None)
                    history        = list(engine.action_history)

                # State badge
                s_html, b_color = _format_cursor_state_badge(cur_state)

                state_ph.markdown(
                    f'<div class="metric-card" style="border-left-color:{b_color};">'
                    f'<div style="color:#aaa;font-size:0.85rem">CURSOR STATE</div>'
                    f'<div>{s_html}</div>'
                    f'</div>', unsafe_allow_html=True,
                )

                if cur_ml_g and cur_ml_g != "None":
                    ml_ph.markdown(
                        f'<div class="metric-card" style="border-left-color:#AB47BC;">'
                        f'<div style="color:#aaa;font-size:0.85rem">CUSTOM ML MODEL PREDICTION</div>'
                        f'<div style="font-size:1.2rem;font-weight:700;color:#CE93D8;">🤖 {cur_ml_g} '
                        f'<span style="font-size:0.85rem;color:#888;">({cur_ml_c*100:.1f}%)</span></div>'
                        f'</div>', unsafe_allow_html=True,
                    )

                if cur_probs is not None:
                    probs_ph.markdown(_format_softmax_bar_html(cur_probs, cur_gesture), unsafe_allow_html=True)

                meta = MOUSE_GESTURE_META.get(cur_gesture, {})
                icon = meta.get("icon", "✋")
                gesture_ph.markdown(
                    f'<div class="metric-card">'
                    f'<div style="color:#aaa;font-size:0.85rem">ACTIVE GESTURE</div>'
                    f'<div class="gesture-name">{icon} {cur_gesture}</div>'
                    f'</div>', unsafe_allow_html=True,
                )

                # Live pinch ratio readout with threshold indicators
                p_color = "#00E676" if cur_pinch_l < pinch_threshold else (
                    "#FFA726" if cur_pinch_l < 0.45 else "#90CAF9"
                )
                pinch_ph.markdown(
                    f'<div class="metric-card" style="border-left-color:{p_color};">'
                    f'<div style="color:#aaa;font-size:0.85rem">PINCH RATIO (INDEX-THUMB)</div>'
                    f'<div style="font-size:1.3rem;font-weight:700;color:{p_color};">'
                    f'{cur_pinch_l:.2f} '
                    f'<span style="font-size:0.85rem;color:#888;">(Trigger &lt; {pinch_threshold:.2f} | Lock &lt; 0.45)</span>'
                    f'</div></div>', unsafe_allow_html=True,
                )

                pos_ph.markdown(f"**Cursor Screen Position:** `X: {cur_pos[0]}, Y: {cur_pos[1]}`")

                action_ph.markdown(
                    f'<div class="metric-card" style="border-left-color:#2196F3;">'
                    f'<div style="color:#aaa;font-size:0.85rem">LAST TRIGGERED ACTION</div>'
                    f'<div class="gesture-name" style="color:#64B5F6">{cur_action}</div>'
                    f'</div>', unsafe_allow_html=True,
                )

                if history:
                    history_ph.markdown("### 🕒 Recent Events")
                    lines = [f"- **{h['time']}**: `{h['gesture']}` → **{h['action']}**"
                             for h in reversed(history[-5:])]
                    history_ph.markdown("\n".join(lines))
            else:
                state_ph.info("Camera is offline. Click **START** to begin tracking.")
                action_ph.markdown(
                    """
                    <div class="metric-card" style="border-left-color:#777;">
                        <div style="color:#aaa;font-size:0.85rem">LAST TRIGGERED ACTION</div>
                        <div class="gesture-name" style="color:#AAA;">Awaiting Stream</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ------------------------------------------------------------------
    # MODE B: OpenCV Direct Desktop Webcam (for Mode 2)
    # ------------------------------------------------------------------
    else:
        with col_video:
            st.subheader("📹 OpenCV Direct Desktop Camera")
            st.caption("Bypasses browser WebRTC permissions. Connects directly to desktop webcam.")
            run_direct = st.checkbox("▶️ Start Direct Camera Stream", value=True, key="mouse_direct_run")
            frame_window = st.empty()

        with col_info:
            st.subheader("📊 Virtual Mouse Telemetry")
            state_ph   = st.empty()
            ml_ph      = st.empty()
            probs_ph   = st.empty()
            gesture_ph = st.empty()
            pinch_ph   = st.empty()
            pos_ph     = st.empty()
            action_ph  = st.empty()
            history_ph = st.empty()

        if run_direct:
            if "direct_mouse_engine" not in st.session_state:
                st.session_state.direct_mouse_engine = CursorEngine(
                    model=_MOUSE_MODEL,
                    detector=_HAND_LANDMARKER,
                    actions_enabled=actions_enabled,
                    **current_settings
                )

            m_engine = st.session_state.direct_mouse_engine
            m_engine.update_settings(**current_settings)

            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(0)

            if not cap.isOpened():
                frame_window.error("❌ Could not open webcam index 0. Make sure no other application is using it.")
            else:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

                stop_camera = st.button("⏹️ Stop Camera", key="stop_mouse_cam_btn")
                while cap.isOpened() and not stop_camera:
                    ret, frame = cap.read()
                    if not ret:
                        time.sleep(0.01)
                        continue

                    frame = cv2.flip(frame, 1)  # Natural mirror view
                    annotated = m_engine.process_bgr_frame(frame, detector_lock=_DETECTOR_LOCK)
                    frame_window.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        channels="RGB",
                        use_column_width=True,
                    )

                    with m_engine.lock:
                        cur_state   = m_engine.cursor_state
                        cur_gesture = m_engine.latest_gesture
                        cur_action  = m_engine.latest_action
                        cur_pos     = m_engine.current_screen_pos
                        cur_pinch_l = m_engine.latest_pinch_left
                        cur_ml_g    = getattr(m_engine, "latest_ml_gesture", "None")
                        cur_ml_c    = getattr(m_engine, "latest_ml_confidence", 0.0)
                        cur_probs   = getattr(m_engine, "latest_probabilities", None)
                        history     = list(m_engine.action_history)

                    s_html, b_color = _format_cursor_state_badge(cur_state)

                    state_ph.markdown(
                        f'<div class="metric-card" style="border-left-color:{b_color};">'
                        f'<div style="color:#aaa;font-size:0.85rem">CURSOR STATE</div>'
                        f'<div>{s_html}</div>'
                        f'</div>', unsafe_allow_html=True,
                    )

                    if cur_ml_g and cur_ml_g != "None":
                        ml_ph.markdown(
                            f'<div class="metric-card" style="border-left-color:#AB47BC;">'
                            f'<div style="color:#aaa;font-size:0.85rem">CUSTOM ML MODEL PREDICTION</div>'
                            f'<div style="font-size:1.2rem;font-weight:700;color:#CE93D8;">🤖 {cur_ml_g} '
                            f'<span style="font-size:0.85rem;color:#888;">({cur_ml_c*100:.1f}%)</span></div>'
                            f'</div>', unsafe_allow_html=True,
                        )

                    if cur_probs is not None:
                        probs_ph.markdown(_format_softmax_bar_html(cur_probs, cur_gesture), unsafe_allow_html=True)

                    meta = MOUSE_GESTURE_META.get(cur_gesture, {})
                    icon = meta.get("icon", "✋")
                    gesture_ph.markdown(
                        f'<div class="metric-card">'
                        f'<div style="color:#aaa;font-size:0.85rem">ACTIVE GESTURE</div>'
                        f'<div class="gesture-name">{icon} {cur_gesture}</div></div>',
                        unsafe_allow_html=True,
                    )
                    p_color = "#00E676" if cur_pinch_l < pinch_threshold else (
                        "#FFA726" if cur_pinch_l < 0.45 else "#90CAF9"
                    )
                    pinch_ph.markdown(
                        f'<div class="metric-card" style="border-left-color:{p_color};">'
                        f'<div style="color:#aaa;font-size:0.85rem">PINCH RATIO (INDEX-THUMB)</div>'
                        f'<div style="font-size:1.3rem;font-weight:700;color:{p_color};">'
                        f'{cur_pinch_l:.2f} '
                        f'<span style="font-size:0.85rem;color:#888;">(Trigger &lt; {pinch_threshold:.2f} | Lock &lt; 0.45)</span>'
                        f'</div></div>', unsafe_allow_html=True,
                    )
                    pos_ph.markdown(f"**Cursor Screen Position:** `X: {cur_pos[0]}, Y: {cur_pos[1]}`")
                    action_ph.markdown(
                        f'<div class="metric-card" style="border-left-color:#2196F3;">'
                        f'<div style="color:#aaa;font-size:0.85rem">ACTION</div>'
                        f'<div class="gesture-name" style="color:#64B5F6">{cur_action}</div></div>',
                        unsafe_allow_html=True,
                    )
                    if history:
                        history_ph.markdown("### 🕒 Recent Events")
                        lines = [f"- **{h['time']}**: `{h['gesture']}` → **{h['action']}**"
                                 for h in reversed(history[-5:])]
                        history_ph.markdown("\n".join(lines))

                    time.sleep(0.01)

                cap.release()
        else:
            frame_window.info("Check **Start Direct Camera Stream** to launch the local webcam.")

    st.divider()
    with st.expander("💡 Virtual Mouse Quick Guide", expanded=False):
        st.markdown(
            """
            ### Pure-ML Virtual Mouse Guide:
            1. **Move Cursor (🖱️ Move Mouse):** Extend your **Index finger only** (tracked from stable palm center `hand[9]`).
               - *Relative Trackpad (Clutching) Mode (Default):* Re-center your hand during Stop Mouse without cursor jumping.
               - *Sensitivity Profiles:* Choose **Precision** (`1.15`, `2.2px`), **Balanced** (`1.80`, `1.5px`), or **Fast** (`2.65`, `1.0px`) in the sidebar.
            2. **Freeze Cursor (🛑 Stop Mouse):** Present an **Open Palm** (all 4 fingers extended). Freezes the cursor immediately and resets momentum.
            3. **Left Click, Double-Click & Drag (👆 Left Click):** Pinch **Index + Thumb**.
               - *Single Click (Default):* Fires **immediately on pinch** at the pre-pinch rollback point (`Enable Pinch-and-Hold Drag` OFF by default).
               - *Double Click:* Two pinches `0.15s–0.90s` apart execute a native double-click.
               - *Opt-in Click-and-Drag:* Enable **Pinch-and-Hold Drag (0.85s hold)** in the sidebar, then hold a pinch `> 0.85s` until `[DRAGGING]` appears.
            4. **Right Click (✌️ Right Click):** Pinch **Middle + Thumb**.
            5. **Scroll (📜 Scroll):** Raise **Index + Middle fingers** together and move vertically.
            6. **Volume Control (🔊/🔉 Volume Up/Down):** Closed fist with thumb pointed up or down.
            7. **Safety Controls:** Removing your hand auto-pauses (`PAUSED (NO HAND)`) and safely releases any active drag; press **`F8`** anytime to toggle OS mouse mute.
            """
        )


# ---------------------------------------------------------
# Streamlit Application Main Entry Point
# ---------------------------------------------------------
def main():
    st.set_page_config(
        page_title="Gesture & Virtual Mouse Control System",
        page_icon="✋",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .main-header { font-size: 2.2rem; font-weight: 700; color: #4CAF50; margin-bottom: 0px; }
        .sub-header  { font-size: 1.05rem; color: #888888; margin-bottom: 20px; }
        .metric-card { background-color: #1e1e24; padding: 15px; border-radius: 10px;
                       border-left: 5px solid #4CAF50; margin-bottom: 12px; }
        .gesture-name{ font-size: 1.4rem; font-weight: 600; color: #FFFFFF; }
        .state-inactive { color: #888888; font-weight: 700; }
        .state-listening{ color: #00C8FF; font-weight: 700; }
        .cursor-moving  { color: #00FF64; font-weight: 700; }
        .cursor-frozen  { color: #FFA500; font-weight: 700; }
        .cursor-idle    { color: #888888; font-weight: 700; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # 1. Pre-warm ALL AI resources in main thread (Mode 1 LSTM + Mode 2 MLP + MediaPipe)
    with st.spinner("⚡ Initializing Gesture Recognition & Virtual Mouse Engines..."):
        try:
            _, model_file, _, _ = load_and_warm_resources()
        except Exception as e:
            st.error(f"❌ Initialization Error: {e}")
            st.stop()

    # 2. Top-Level Mode Switcher in Sidebar
    st.sidebar.markdown("## 🎮 Operating Mode")
    app_mode = st.sidebar.radio(
        "Select System Mode",
        options=["Mode 1: Multimedia Navigation", "Mode 2: Virtual Mouse & Cursor Control"],
        index=0,
        help="Switch between discrete multimedia gestures (swiping, zooming, hotkeys) and continuous virtual mouse control (pointing, clicks, scrolling).",
    )
    st.sidebar.divider()

    # 3. Route to active mode renderer
    if app_mode == "Mode 1: Multimedia Navigation":
        _render_mode_1(model_file)
    else:
        _render_mode_2()


if __name__ == "__main__":
    main()
