import collections
import csv
import datetime
import json
import os
import threading
import time

# Suppress TensorFlow and MediaPipe/glog noise before any imports
os.environ["TF_CPP_MIN_LOG_LEVEL"]    = "3"   # hides INFO + WARNING from TF C++ layer
os.environ["GLOG_minloglevel"]         = "3"   # hides MediaPipe glog warnings
os.environ["TF_ENABLE_ONEDNN_OPTS"]   = "0"   # suppresses oneDNN info messages

import av
import cv2
import numpy as np
import pyautogui
import streamlit as st
import tensorflow as tf
tf.get_logger().setLevel("ERROR")     # silence TF Python logger too
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    RTCConfiguration,
    WebRtcMode,
)

# ---------------------------------------------------------
# PyAutoGUI Safety Settings
# ---------------------------------------------------------
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05

# ---------------------------------------------------------
# Tunable Thresholds (all in one place)
# ---------------------------------------------------------
BUFFER_SIZE             = 37       # LSTM window size (frames)
NUM_LANDMARKS           = 21
NUM_COORDS              = 63       # 21 * 3 (x, y, z)

STEP_FRAMES             = 10      # Classify every N frames
PALM_HOLD_SECONDS       = 0.5     # Hold open palm this long to activate
LISTEN_WINDOW_SECONDS   = 8.0     # Listening window duration (s)
MIN_MOTION_VELOCITY     = 0.005   # Skip classification below this velocity
SWIPE_AXIS_RATIO        = 0.6     # Min directional ratio for swipe acceptance
CONFIDENCE_THRESHOLD    = 0.70    # Min confidence to confirm a gesture
SMOOTHING_VOTES         = 3       # Consecutive matching windows required
ACTION_COOLDOWN         = 0.8     # Seconds between executed actions
NO_HAND_RESET_FRAMES    = 5       # Frames without hand → reset + INACTIVE
FIST_HOLD_SECONDS       = 0.5     # Hold closed fist this long to stop listening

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
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# ---------------------------------------------------------
# Gesture → PyAutoGUI Action Map (unchanged)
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
        "description": "Press Escape",
        "action": lambda: pyautogui.press("esc"),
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

# Swipe gesture names (need directional check)
SWIPE_GESTURES = {"Swiping Left", "Swiping Right", "Swiping Up", "Swiping Down"}

# ---------------------------------------------------------
# Thread-Safe Debug Logging
# ---------------------------------------------------------
_log_lock = threading.Lock()


def log_event(
    state, hand_detected, motion_velocity, window_id,
    predicted_class, confidence, top3_classes,
    smoothed_class, action_triggered, hand_landmarks="",
):
    """Append one row to debug_log.csv (thread-safe)."""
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
    with _log_lock:
        write_header = not os.path.exists(DEBUG_LOG_PATH)
        with open(DEBUG_LOG_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)


# ---------------------------------------------------------
# Standalone Helper Functions
# ---------------------------------------------------------

def is_fist_closed(landmarks_list) -> bool:
    """
    Return True when at least 3 of the 4 main fingers are curled (closed fist).
    Opposite of is_palm_open — used as the STOP gesture while LISTENING.
    """
    if not landmarks_list or len(landmarks_list) < 21:
        return False

    lm = landmarks_list

    def dist2d(a, b):
        return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5

    wrist = lm[0]

    # Finger curled: tip CLOSER to wrist than PIP joint
    index_curl  = dist2d(lm[8],  wrist) < dist2d(lm[6],  wrist)
    middle_curl = dist2d(lm[12], wrist) < dist2d(lm[10], wrist)
    ring_curl   = dist2d(lm[16], wrist) < dist2d(lm[14], wrist)
    pinky_curl  = dist2d(lm[20], wrist) < dist2d(lm[18], wrist)

    return sum([index_curl, middle_curl, ring_curl, pinky_curl]) >= 3


def is_palm_open(landmarks_list) -> bool:
    """
    Return True when at least 3 of the 4 main fingers are extended.
    Relaxed check: no palm-facing requirement (cross-product is unreliable
    under typical webcam lighting and angles).
    landmarks_list: list of 21 NormalizedLandmark objects (with .x, .y, .z).
    """
    if not landmarks_list or len(landmarks_list) < 21:
        return False

    lm = landmarks_list

    def dist2d(a, b):
        """2-D distance (x,y only) — more stable than 3-D with noisy z."""
        return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5

    wrist = lm[0]

    # Finger extended: tip farther from wrist than its PIP joint (2-D)
    index_ext  = dist2d(lm[8],  wrist) > dist2d(lm[6],  wrist)
    middle_ext = dist2d(lm[12], wrist) > dist2d(lm[10], wrist)
    ring_ext   = dist2d(lm[16], wrist) > dist2d(lm[14], wrist)
    pinky_ext  = dist2d(lm[20], wrist) > dist2d(lm[18], wrist)

    # Require at least 3 of the 4 fingers extended (thumb intentionally excluded
    # — it moves unpredictably and varies by hand orientation)
    fingers_extended = sum([index_ext, middle_ext, ring_ext, pinky_ext])
    return fingers_extended >= 3


def compute_motion_velocity(buffer: collections.deque) -> float:
    """
    Mean L2 distance between consecutive frames in the buffer.
    Returns 0.0 for empty / all-zero buffers.
    """
    frames = list(buffer)
    if len(frames) < 2:
        return 0.0

    total, count = 0.0, 0
    for i in range(1, len(frames)):
        diff = frames[i] - frames[i - 1]
        norm = float(np.linalg.norm(diff))
        if norm > 0:
            total += norm
            count += 1

    return total / count if count > 0 else 0.0


def check_swipe_direction(buffer: collections.deque, gesture_name: str) -> bool:
    """
    For swipe gestures, verify the motion is predominantly along the right axis.
    Returns True for non-swipe gestures (no check needed).
    """
    if gesture_name not in SWIPE_GESTURES:
        return True

    frames = [f for f in buffer if np.any(f != 0)]
    if len(frames) < 2:
        return False

    # Wrist x,y are the first two coords of each 63-dim vector
    first, last = frames[0], frames[-1]
    dx = abs(float(last[0]) - float(first[0]))
    dy = abs(float(last[1]) - float(first[1]))
    total = dx + dy + 1e-6

    if gesture_name in ("Swiping Left", "Swiping Right"):
        return dx / total >= SWIPE_AXIS_RATIO
    else:  # Swiping Up / Swiping Down
        return dy / total >= SWIPE_AXIS_RATIO


def classify_window(model, buffer: collections.deque, mapping: dict):
    """
    Run model on current buffer.
    Returns (predicted_class: str, confidence: float, top3: list[tuple])
    """
    input_seq = np.expand_dims(np.array(buffer), axis=0).astype(np.float32)
    preds = model.predict(input_seq, verbose=0)[0]

    pred_idx = int(np.argmax(preds))
    confidence = float(preds[pred_idx])
    gesture_name = mapping.get(str(pred_idx), "Unknown")

    # Build top-3
    top_indices = np.argsort(preds)[::-1][:3]
    top3 = [(mapping.get(str(int(i)), "Unknown"), float(preds[i])) for i in top_indices]

    return gesture_name, confidence, top3


def update_temporal_smoother(
    smoother_deque: collections.deque,
    predicted_class: str,
    confidence: float,
) -> str:
    """
    Append prediction to smoother deque (maxlen=SMOOTHING_VOTES).
    Returns confirmed class if all recent predictions agree and avg confidence
    exceeds CONFIDENCE_THRESHOLD, otherwise returns None.
    """
    smoother_deque.append((predicted_class, confidence))

    if len(smoother_deque) < SMOOTHING_VOTES:
        return None

    classes = [item[0] for item in smoother_deque]
    confs   = [item[1] for item in smoother_deque]

    if len(set(classes)) == 1 and sum(confs) / len(confs) >= CONFIDENCE_THRESHOLD:
        return classes[0]

    return None


# ---------------------------------------------------------
# Resource Loading — module-level globals (loaded once in main thread)
# Using plain globals instead of @st.cache_resource so the background
# webrtc worker thread can access them without a Streamlit context.
# ---------------------------------------------------------

_GESTURE_MODEL    = None
_MODEL_NAME       = None
_LABEL_MAPPING    = None
_HAND_LANDMARKER  = None


def _load_all_resources():
    """
    Called once from main() (main thread) before webrtc_streamer.
    Populates module-level globals so GestureVideoProcessor.__init__
    (which runs in a background thread) can reference them directly.
    """
    global _GESTURE_MODEL, _MODEL_NAME, _LABEL_MAPPING, _HAND_LANDMARKER

    if _GESTURE_MODEL is None:
        candidates = ["gesture_model_legacy.h5", "gesture_model.h5"]
        for path in candidates:
            if os.path.exists(path):
                try:
                    _GESTURE_MODEL = tf.keras.models.load_model(path)
                    _MODEL_NAME    = path
                    break
                except Exception:
                    continue
        if _GESTURE_MODEL is None:
            raise FileNotFoundError("Could not find a valid gesture model .h5 file.")

    if _LABEL_MAPPING is None:
        mapping_path = "label_mapping.json"
        if not os.path.exists(mapping_path):
            raise FileNotFoundError(f"Missing {mapping_path}")
        with open(mapping_path, "r") as f:
            data = json.load(f)
        _LABEL_MAPPING = data["idx_to_label"]

    if _HAND_LANDMARKER is None:
        task_path = "hand_landmarker.task"
        if not os.path.exists(task_path):
            raise FileNotFoundError(f"Missing {task_path}")
        base_options = python.BaseOptions(model_asset_path=task_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            running_mode=vision.RunningMode.IMAGE,
        )
        _HAND_LANDMARKER = vision.HandLandmarker.create_from_options(options)

    return _GESTURE_MODEL, _MODEL_NAME, _LABEL_MAPPING, _HAND_LANDMARKER


# ---------------------------------------------------------
# State Machine Colors
# ---------------------------------------------------------
STATE_COLORS = {
    "INACTIVE":  (128, 128, 128),
    "LISTENING": (0, 200, 255),
    "ACTIVE":    (0, 255, 100),
}

STATE_EMOJI = {
    "INACTIVE":  "⚫",
    "LISTENING": "🟡",
    "ACTIVE":    "🟢",
}


# ---------------------------------------------------------
# Video Processor
# ---------------------------------------------------------
class GestureVideoProcessor(VideoProcessorBase):

    def __init__(self):
        self.lock = threading.Lock()

        # --- State machine ---
        self.system_state    = "INACTIVE"   # "INACTIVE" | "LISTENING"
        self.listen_start_time = 0.0

        # --- Palm activation tracking ---
        self.palm_hold_start = None         # monotonic time when palm first detected
        self.fist_hold_start = None         # monotonic time when fist first detected (stop)

        # --- Frame buffer & hand presence ---
        self.frame_buffer      = collections.deque(maxlen=BUFFER_SIZE)
        self.hand_pres_history = collections.deque(maxlen=BUFFER_SIZE)
        self.no_hand_streak    = 0

        # --- Temporal smoothing ---
        self.smoother        = collections.deque(maxlen=SMOOTHING_VOTES)
        self.window_id       = 0
        self.frames_since_classify = 0

        # --- Cooldown ---
        self.last_action_time       = 0.0
        self.last_confirmed_gesture = "none"

        # --- UI telemetry (read by main thread under self.lock) ---
        self.latest_gesture    = "Waiting..."
        self.latest_confidence = 0.0
        self.latest_state      = "INACTIVE"
        self.latest_action     = "None"
        self.latest_velocity   = 0.0
        self.latest_smoothed   = "none"
        self.action_history    = []          # list of dicts

        # --- Configurable settings (updated from UI) ---
        self.confidence_threshold  = CONFIDENCE_THRESHOLD
        self.cooldown_seconds      = ACTION_COOLDOWN
        self.actions_enabled       = True
        self.draw_overlay          = True
        self.palm_hold_threshold   = PALM_HOLD_SECONDS
        self.velocity_threshold    = MIN_MOTION_VELOCITY
        self.swipe_axis_ratio      = SWIPE_AXIS_RATIO
        self.smoothing_votes_cfg   = SMOOTHING_VOTES
        self.listen_window_cfg     = LISTEN_WINDOW_SECONDS

        # --- Resources (pre-loaded in main thread, safe to reference here) ---
        self.model      = _GESTURE_MODEL
        self.model_name = _MODEL_NAME
        self.mapping    = _LABEL_MAPPING
        self.detector   = _HAND_LANDMARKER

    # ------------------------------------------------------------------
    def update_settings(
        self,
        threshold, cooldown, enabled, overlay,
        palm_hold=PALM_HOLD_SECONDS,
        velocity_threshold=MIN_MOTION_VELOCITY,
        swipe_ratio=SWIPE_AXIS_RATIO,
        smoothing_votes=SMOOTHING_VOTES,
        listen_window=LISTEN_WINDOW_SECONDS,
    ):
        with self.lock:
            self.confidence_threshold = threshold
            self.cooldown_seconds     = cooldown
            self.actions_enabled      = enabled
            self.draw_overlay         = overlay
            self.palm_hold_threshold  = palm_hold
            self.velocity_threshold   = velocity_threshold
            self.swipe_axis_ratio     = swipe_ratio
            self.smoothing_votes_cfg  = smoothing_votes
            self.listen_window_cfg    = listen_window

    # ------------------------------------------------------------------
    def manual_activate(self):
        """Called from the UI 'Start Listening' button."""
        with self.lock:
            self.system_state     = "LISTENING"
            self.listen_start_time = time.monotonic()
            self.smoother.clear()

    # ------------------------------------------------------------------
    def _reset_to_inactive(self):
        """Reset buffers and return to INACTIVE (call without lock held)."""
        self.system_state    = "INACTIVE"
        self.palm_hold_start = None
        self.fist_hold_start = None
        self.frame_buffer.clear()
        self.smoother.clear()
        self.no_hand_streak  = 0

    # ------------------------------------------------------------------
    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        h, w, _ = img.shape

        # ---- 1. MediaPipe detection ----
        rgb      = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        try:
            result = self.detector.detect(mp_image)
        except Exception:
            result = None

        has_hand        = False
        raw_landmarks   = []
        frame_features  = np.zeros(NUM_COORDS, dtype=np.float32)
        landmark_pixels = []
        landmark_json   = ""

        if result and result.hand_landmarks and len(result.hand_landmarks) > 0:
            has_hand     = True
            hand         = result.hand_landmarks[0]
            raw_landmarks = hand
            coords       = []
            lm_data      = []
            for lm in hand:
                coords.extend([lm.x, lm.y, lm.z])
                landmark_pixels.append((int(lm.x * w), int(lm.y * h)))
                lm_data.append({"x": round(lm.x, 5), "y": round(lm.y, 5), "z": round(lm.z, 5)})
            frame_features = np.array(coords, dtype=np.float32)
            landmark_json  = json.dumps(lm_data)

            # Draw skeleton
            if self.draw_overlay:
                for p1, p2 in HAND_CONNECTIONS:
                    if p1 < len(landmark_pixels) and p2 < len(landmark_pixels):
                        cv2.line(img, landmark_pixels[p1], landmark_pixels[p2], (0, 230, 255), 2)
                for px, py in landmark_pixels:
                    cv2.circle(img, (px, py), 4, (0, 255, 128), -1)
                    cv2.circle(img, (px, py), 5, (0, 100, 50), 1)

        # ---- 2. Hand-presence tracking ----
        if has_hand:
            self.no_hand_streak = 0
        else:
            self.no_hand_streak += 1

        self.hand_pres_history.append(has_hand)

        # ---- 3. No-hand reset ----
        if self.no_hand_streak > NO_HAND_RESET_FRAMES:
            self._reset_to_inactive()

        # ---- 4. Palm activation gate (only when INACTIVE) ----
        now = time.monotonic()
        if has_hand and self.system_state == "INACTIVE":
            if is_palm_open(raw_landmarks):
                if self.palm_hold_start is None:
                    self.palm_hold_start = now
                held = now - self.palm_hold_start
                if held >= self.palm_hold_threshold:
                    self.system_state      = "LISTENING"
                    self.listen_start_time = now
                    self.palm_hold_start   = None
                    self.smoother.clear()
            else:
                self.palm_hold_start = None

        # ---- 5. Listening window timeout ----
        if self.system_state == "LISTENING":
            if (now - self.listen_start_time) > self.listen_window_cfg:
                self._reset_to_inactive()

        # ---- 5b. Fist stop gesture (while LISTENING) ----
        if has_hand and self.system_state == "LISTENING":
            if is_fist_closed(raw_landmarks):
                if self.fist_hold_start is None:
                    self.fist_hold_start = now
                if (now - self.fist_hold_start) >= FIST_HOLD_SECONDS:
                    self._reset_to_inactive()   # user cancelled listening
            else:
                self.fist_hold_start = None

        # ---- 6. Accumulate frame into buffer ----
        self.frame_buffer.append(frame_features)
        self.frames_since_classify += 1

        # ---- 7. Classification block (only when LISTENING + buffer full) ----
        action_triggered_str = "none"
        smoothed_class       = "none"
        predicted_class      = "none"
        confidence_val       = 0.0
        velocity             = 0.0
        top3_str             = ""

        if (
            self.system_state == "LISTENING"
            and len(self.frame_buffer) == BUFFER_SIZE
            and self.frames_since_classify >= STEP_FRAMES
        ):
            self.frames_since_classify = 0
            self.window_id += 1
            current_window_id = self.window_id

            # --- Motion pre-filter ---
            velocity = compute_motion_velocity(self.frame_buffer)
            if velocity < self.velocity_threshold:
                log_event(
                    state=self.system_state, hand_detected=has_hand,
                    motion_velocity=velocity, window_id=current_window_id,
                    predicted_class="none", confidence=0.0,
                    top3_classes="motion_too_low",
                    smoothed_class="none", action_triggered="none",
                    hand_landmarks=landmark_json,
                )
            else:
                # --- Classify ---
                try:
                    predicted_class, confidence_val, top3 = classify_window(
                        self.model, self.frame_buffer, self.mapping
                    )
                    top3_str = ", ".join(f"{n}:{v:.3f}" for n, v in top3)

                    # --- Swipe direction filter ---
                    direction_ok = check_swipe_direction(self.frame_buffer, predicted_class)
                    if not direction_ok:
                        predicted_class = "none"
                        confidence_val  = 0.0
                        smoothed_class  = "none"
                    else:
                        # --- Temporal smoother ---
                        confirmed = update_temporal_smoother(
                            self.smoother, predicted_class, confidence_val
                        )
                        if confirmed and confirmed != "Doing other things":
                            smoothed_class = confirmed

                            # --- Cooldown check ---
                            if (now - self.last_action_time) >= self.cooldown_seconds:
                                action_info = GESTURE_ACTION_MAP.get(confirmed, {})
                                action_fn   = action_info.get("action")
                                if action_fn and self.actions_enabled:
                                    try:
                                        action_fn()
                                        action_triggered_str = action_info.get("description", confirmed)
                                        self.last_action_time = now

                                        with self.lock:
                                            self.latest_action = (
                                                f"{action_info.get('icon', '')} "
                                                f"{action_info.get('description', confirmed)}"
                                            )
                                            self.action_history.append({
                                                "time":       time.strftime("%H:%M:%S"),
                                                "gesture":    confirmed,
                                                "action":     action_info.get("description", confirmed),
                                                "confidence": f"{confidence_val:.1%}",
                                            })
                                            if len(self.action_history) > 10:
                                                self.action_history.pop(0)
                                    except Exception as act_err:
                                        action_triggered_str = f"error: {act_err}"

                                # Return to inactive after gesture fires
                                self._reset_to_inactive()

                except Exception:
                    predicted_class = "error"
                    confidence_val  = 0.0

                log_event(
                    state=self.system_state, hand_detected=has_hand,
                    motion_velocity=velocity, window_id=current_window_id,
                    predicted_class=predicted_class, confidence=confidence_val,
                    top3_classes=top3_str, smoothed_class=smoothed_class,
                    action_triggered=action_triggered_str,
                    hand_landmarks=landmark_json,
                )

        # ---- 8. Update UI telemetry ----
        with self.lock:
            self.latest_state      = self.system_state
            self.latest_velocity   = velocity
            if predicted_class not in ("none", "error", ""):
                self.latest_gesture    = predicted_class
                self.latest_confidence = confidence_val
            if smoothed_class != "none":
                self.latest_smoothed = smoothed_class

        # ---- 9. Draw HUD ----
        if self.draw_overlay:
            self._draw_hud(img, w, h, now, velocity)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

    # ------------------------------------------------------------------
    def _draw_hud(self, img, w, h, now, velocity):
        """Draw semi-transparent HUD with state badge on the camera frame."""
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

        # State badge (top-left pill)
        badge_text = f"[{state}]"
        cv2.putText(img, badge_text, (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, state_color, 2, cv2.LINE_AA)

        # Palm progress bar (when in INACTIVE and palm is being held)
        if state == "INACTIVE" and self.palm_hold_start is not None:
            held    = now - self.palm_hold_start
            ratio   = min(held / self.palm_hold_threshold, 1.0)
            bar_w   = int(w * 0.4 * ratio)
            cv2.rectangle(img, (12, 30), (12 + int(w * 0.4), 38), (60, 60, 60), -1)
            cv2.rectangle(img, (12, 30), (12 + bar_w, 38),         (0, 220, 255), -1)
            cv2.putText(img, "PALM HOLD", (14, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 220, 255), 1, cv2.LINE_AA)

        # Fist stop progress bar (when LISTENING and fist is being held)
        if state == "LISTENING" and self.fist_hold_start is not None:
            held  = now - self.fist_hold_start
            ratio = min(held / FIST_HOLD_SECONDS, 1.0)
            bar_w = int(w * 0.4 * ratio)
            cv2.rectangle(img, (12, 30), (12 + int(w * 0.4), 38), (60, 60, 60), -1)
            cv2.rectangle(img, (12, 30), (12 + bar_w, 38),         (0, 60, 220), -1)
            cv2.putText(img, "FIST → STOP", (14, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 120, 255), 1, cv2.LINE_AA)

        # Gesture + confidence (right side)
        if gesture not in ("Waiting...", "No Hand Detected", "none"):
            g_color = (0, 255, 100) if conf >= self.confidence_threshold else (0, 180, 255)
            g_text  = f"{gesture} ({conf:.0%})"
        else:
            g_color = (180, 180, 180)
            g_text  = gesture

        cv2.putText(img, g_text, (160, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, g_color, 2, cv2.LINE_AA)

        # Velocity + buffer
        info_text = f"v={velocity:.4f}  buf={buf_len}/{BUFFER_SIZE}"
        cv2.putText(img, info_text, (160, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)

        # Last triggered action (bottom-left)
        if elapsed < 1.5 and action != "None":
            cv2.putText(img, f">> {action}", (12, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 240, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------
# Streamlit Application UI
# ---------------------------------------------------------
def main():
    st.set_page_config(
        page_title="Gesture Control System",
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
        .state-active   { color: #00FF64; font-weight: 700; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<p class="main-header">✋ Real-Time Gesture Control System</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Control your PC hands-free using MediaPipe + LSTM. '
        'Hold an open palm to activate, then perform a gesture.</p>',
        unsafe_allow_html=True,
    )

    # Load all resources in the main (Streamlit) thread so the background
    # webrtc worker thread can safely reference the module globals.
    try:
        model, model_file, _, _ = _load_all_resources()
    except Exception as e:
        st.error(f"Initialization error: {e}")
        st.stop()

    # ------------------------------------------------------------------
    # Sidebar
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Settings & Controls")

        actions_enabled = st.checkbox(
            "Enable PyAutoGUI Actions", value=True,
            help="When checked, confirmed gestures will trigger real keyboard/mouse actions.",
        )
        draw_overlay = st.checkbox(
            "Show Hand Landmarks & HUD", value=True,
            help="Render real-time hand skeleton and status HUD on the video stream.",
        )

        st.subheader("🎯 Confidence & Cooldown")
        conf_threshold = st.slider(
            "Confidence Threshold", 0.50, 0.95, CONFIDENCE_THRESHOLD, 0.05,
            help="Minimum model confidence (after temporal smoothing) to execute an action.",
        )
        cooldown_sec = st.slider(
            "Action Cooldown (s)", 0.5, 3.0, ACTION_COOLDOWN, 0.25,
            help="Minimum time between consecutive action triggers.",
        )

        st.subheader("🖐 Activation Gate")
        palm_hold = st.slider(
            "Palm Hold Duration (s)", 0.3, 2.0, PALM_HOLD_SECONDS, 0.1,
            help="How long to hold open palm to enter LISTENING state.",
        )
        listen_window = st.slider(
            "Listening Window (s)", 3.0, 15.0, LISTEN_WINDOW_SECONDS, 1.0,
            help="How long the system stays in LISTENING state before timing out.",
        )

        st.subheader("🏃 Motion Filter")
        vel_threshold = st.slider(
            "Min Motion Velocity", 0.001, 0.020, MIN_MOTION_VELOCITY, 0.001,
            format="%.3f",
            help="Skip classification when hand is too still (reduces false positives).",
        )
        swipe_ratio = st.slider(
            "Swipe Axis Ratio", 0.4, 0.9, SWIPE_AXIS_RATIO, 0.05,
            help="Fraction of motion that must be along the swipe axis to accept the gesture.",
        )

        st.subheader("📈 Temporal Smoothing")
        smoothing_votes = st.slider(
            "Smoothing Votes Required", 1, 5, SMOOTHING_VOTES, 1,
            help="Number of consecutive matching windows required to confirm a gesture.",
        )

        st.divider()

        st.subheader("🤖 Model Info")
        st.caption(f"**Model:** `{_MODEL_NAME}`")
        st.caption("**Architecture:** 2-layer LSTM + Dense (Keras 2 / TF 2.13)")
        st.caption("**Input Shape:** `(37 frames, 63 coords)`")

        st.divider()

        st.subheader("📋 Gesture Mappings")
        for g_name, info in GESTURE_ACTION_MAP.items():
            if info["action"] is not None:
                st.markdown(f"**{info['icon']} {g_name}** → `{info['description']}`")
            else:
                st.markdown(f"**{info['icon']} {g_name}** → *(Idle)*")

    # ------------------------------------------------------------------
    # Main layout: video | info
    # ------------------------------------------------------------------
    col_video, col_info = st.columns([1.6, 1.0], gap="medium")

    with col_video:
        st.subheader("📹 Live Video Stream")
        st.caption(
            "Click **START**, then hold an **open palm** toward the camera for "
            f"{PALM_HOLD_SECONDS:.1f}s to activate. Or press **Start Listening** below."
        )

        rtc_config = RTCConfiguration(
            {"iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]},
                {"urls": ["stun:stun1.l.google.com:19302"]},
                {"urls": ["stun:stun2.l.google.com:19302"]},
                {"urls": ["stun:stun.cloudflare.com:3478"]},
            ]}
        )

        webrtc_ctx = webrtc_streamer(
            key="gesture-control-streamer",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=rtc_config,
            media_stream_constraints={"video": True, "audio": False},
            video_processor_factory=GestureVideoProcessor,
            async_processing=True,
        )

        if webrtc_ctx.video_processor:
            webrtc_ctx.video_processor.update_settings(
                threshold        = conf_threshold,
                cooldown         = cooldown_sec,
                enabled          = actions_enabled,
                overlay          = draw_overlay,
                palm_hold        = palm_hold,
                velocity_threshold = vel_threshold,
                swipe_ratio      = swipe_ratio,
                smoothing_votes  = smoothing_votes,
                listen_window    = listen_window,
            )

        # Manual activation button
        if webrtc_ctx.video_processor:
            if st.button("🎙️ Start Listening (Manual)"):
                webrtc_ctx.video_processor.manual_activate()
                st.success("Listening activated for "
                           f"{listen_window:.0f}s — perform a gesture now!")

    # ------------------------------------------------------------------
    # Info column
    # ------------------------------------------------------------------
    with col_info:
        st.subheader("📊 Recognition Status")

        state_placeholder      = st.empty()
        gesture_placeholder    = st.empty()
        velocity_placeholder   = st.empty()
        confidence_placeholder = st.empty()
        action_placeholder     = st.empty()
        history_placeholder    = st.empty()

        if webrtc_ctx.video_processor:
            proc = webrtc_ctx.video_processor
            with proc.lock:
                cur_state   = proc.latest_state
                cur_gesture = proc.latest_gesture
                cur_conf    = proc.latest_confidence
                cur_action  = proc.latest_action
                cur_vel     = proc.latest_velocity
                cur_smoothed = proc.latest_smoothed
                history     = list(proc.action_history)

            # State badge
            css_class = {
                "INACTIVE":  "state-inactive",
                "LISTENING": "state-listening",
                "ACTIVE":    "state-active",
            }.get(cur_state, "state-inactive")
            emoji = STATE_EMOJI.get(cur_state, "⚫")

            state_placeholder.markdown(
                f"""
                <div class="metric-card" style="border-left-color:#555;">
                    <div style="color:#AAAAAA;font-size:0.85rem;">SYSTEM STATE</div>
                    <div class="{css_class}" style="font-size:1.6rem;">{emoji} {cur_state}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Gesture
            icon = GESTURE_ACTION_MAP.get(cur_gesture, {}).get("icon", "✋")
            gesture_placeholder.markdown(
                f"""
                <div class="metric-card">
                    <div style="color:#AAAAAA;font-size:0.85rem;">RECOGNIZED GESTURE</div>
                    <div class="gesture-name">{icon} {cur_gesture}</div>
                    <div style="color:#888;font-size:0.80rem;">smoothed: {cur_smoothed}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Velocity
            velocity_placeholder.markdown(
                f"**Motion velocity:** `{cur_vel:.5f}` "
                f"(threshold: `{vel_threshold:.3f}`)"
            )

            # Confidence bar
            confidence_placeholder.progress(
                min(max(cur_conf, 0.0), 1.0),
                text=f"Confidence: {cur_conf:.1%}",
            )

            # Last action
            action_placeholder.markdown(
                f"""
                <div class="metric-card" style="border-left-color:#2196F3;">
                    <div style="color:#AAAAAA;font-size:0.85rem;">LAST TRIGGERED ACTION</div>
                    <div class="gesture-name" style="color:#64B5F6;">{cur_action}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Recent action history
            if history:
                history_placeholder.markdown("### 🕒 Recent Actions")
                lines = []
                for item in reversed(history[-5:]):
                    lines.append(
                        f"- **{item['time']}**: `{item['gesture']}` "
                        f"({item['confidence']}) → **{item['action']}**"
                    )
                history_placeholder.markdown("\n".join(lines))

            # Debug log viewer
            with st.expander("🐛 Debug Log (last 10 rows)", expanded=False):
                if os.path.exists(DEBUG_LOG_PATH):
                    try:
                        import pandas as pd
                        df = pd.read_csv(DEBUG_LOG_PATH)
                        st.dataframe(
                            df.tail(10)[
                                ["timestamp", "state", "hand_detected",
                                 "motion_velocity", "predicted_class",
                                 "confidence", "smoothed_class", "action_triggered"]
                            ],
                            use_container_width=True,
                        )
                    except Exception as e:
                        st.caption(f"Could not load log: {e}")
                else:
                    st.caption("debug_log.csv not yet created — start the camera to generate events.")

        else:
            state_placeholder.info("Camera offline. Click **START** on the video feed to begin.")
            confidence_placeholder.progress(0, text="Confidence: 0.0%")
            action_placeholder.markdown(
                """
                <div class="metric-card" style="border-left-color:#777;">
                    <div style="color:#AAAAAA;font-size:0.85rem;">LAST TRIGGERED ACTION</div>
                    <div class="gesture-name" style="color:#AAA;">Awaiting Stream</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("💡 How to Use", expanded=False):
            st.markdown(
                f"""
                1. **Click START** on the video feed to turn on the camera.
                2. **Hold an open palm** toward the camera for **{PALM_HOLD_SECONDS:.1f}s** (watch the yellow progress bar).
                3. The state changes to **🟡 LISTENING** — you have **{LISTEN_WINDOW_SECONDS:.0f}s** to perform a gesture.
                4. After a gesture is confirmed the system returns to **⚫ INACTIVE**.
                5. Use **Start Listening (Manual)** button to skip palm activation.
                6. Adjust sliders to tune sensitivity for your environment.

                **Safety:** Move your mouse to any screen corner to abort PyAutoGUI actions.
                You can also uncheck *Enable PyAutoGUI Actions* to test recognition without firing keys.
                """
            )


if __name__ == "__main__":
    main()
