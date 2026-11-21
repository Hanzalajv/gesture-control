import collections
import json
import math
import os
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pyautogui
from tensorflow.keras import layers, models

# ---------------------------------------------------------
# PyAutoGUI Safety & Performance Settings
# ---------------------------------------------------------
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.0  # Set to 0 for responsive virtual mouse tracking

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

# 7 Geometric Gestures Metadata (Screenshot completely removed)
MOUSE_GESTURE_META = {
    "Move Mouse":   {"icon": "🖱️", "desc": "Cursor Active",     "color": (0, 255, 100)},
    "Stop Mouse":   {"icon": "🛑", "desc": "Cursor Frozen",     "color": (0, 165, 255)},
    "Left Click":   {"icon": "👆", "desc": "Left Click",        "color": (0, 240, 255)},
    "Right Click":  {"icon": "✌️", "desc": "Right Click",       "color": (255, 100, 255)},
    "Scroll":       {"icon": "📜", "desc": "Scroll Active",     "color": (100, 200, 255)},
    "Volume Up":    {"icon": "🔊", "desc": "Volume Up",         "color": (0, 230, 255)},
    "Volume Down":  {"icon": "🔉", "desc": "Volume Down",       "color": (0, 180, 255)},
}


def euclidean_2d(p1, p2) -> float:
    """Compute 2D Euclidean distance between two landmarks in normalized camera coordinates."""
    return ((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2) ** 0.5


def load_mouse_model(weights_path: str = "mouse_model_weights.npz", num_classes: int = 8):
    """Retained for backward compatibility if needed."""
    if not os.path.exists(weights_path):
        return None
    model = models.Sequential([
        layers.Input(shape=(63,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    data = np.load(weights_path)
    model.set_weights([data[f"arr_{i}"] for i in range(len(data.files))])
    return model


def normalize_landmarks(landmarks) -> np.ndarray:
    """
    Normalize 21 hand landmarks relative to wrist and scale by max Euclidean norm.
    Returns flattened float32 vector of shape (63,).
    """
    if hasattr(landmarks[0], "x"):
        coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    else:
        coords = np.array(landmarks, dtype=np.float32).reshape(21, 3)

    coords -= coords[0]  # Center at wrist (landmark 0)
    scale = np.max(np.linalg.norm(coords, axis=1))
    if scale > 1e-6:
        coords /= scale
    return coords.flatten()


class VirtualMouseEngine:
    """
    Mode 2: Virtual Mouse & Cursor Control Engine.
    Powered by scale-invariant MediaPipe landmark geometry and relative trackpad ("clutching")
    navigation for comfortable, edge-to-edge desktop control without camera frame bounds.
    """

    def __init__(
        self,
        model=None,
        mapping: Optional[Dict[str, str]] = None,
        detector=None,
        actions_enabled: bool = True,
        alpha: float = 0.35,
        pinch_threshold: float = 0.28,
        scroll_speed: float = 1200.0,
        margin: float = 0.15,
        mirror_x: bool = True,
        tracking_mode: str = "relative",
        sensitivity: float = 1.8,
        use_acceleration: bool = True,
    ):
        self.lock = threading.Lock()

        # Engine Components
        self.model = model
        self.mapping = mapping or {}
        self.detector = detector

        # Configurable Parameters
        self.actions_enabled = actions_enabled
        self.alpha = float(alpha)                              # EMA smoothing factor [0.10, 0.80]
        self.pinch_threshold = float(pinch_threshold)          # Scale-invariant pinch threshold [0.20, 0.40]
        self.scroll_speed = float(scroll_speed)                # Continuous scroll multiplier [500, 2500]
        self.margin = float(margin)                            # Active tracking box margin [0.05, 0.30]
        self.mirror_x = bool(mirror_x)                         # Match natural hand direction
        self.tracking_mode = str(tracking_mode).lower()        # "relative" (default) or "absolute"
        self.sensitivity = float(sensitivity)                  # Relative sensitivity multiplier [0.8, 3.5]
        self.use_acceleration = bool(use_acceleration)         # Gentle pointer acceleration on fast flicks

        # Screen Dimensions
        try:
            self.screen_w, self.screen_h = pyautogui.size()
        except Exception:
            self.screen_w, self.screen_h = 1920, 1080

        # Cursor State & Coordinates
        self.cursor_state = "IDLE"  # "MOVING", "FROZEN", "IDLE"
        self.cursor_x = float(self.screen_w // 2)
        self.cursor_y = float(self.screen_h // 2)
        self.current_screen_pos = (int(self.cursor_x), int(self.cursor_y))

        # Relative Trackpad ("Clutching") State
        self.prev_index_pos: Optional[Tuple[float, float]] = None
        self.smooth_dx = 0.0
        self.smooth_dy = 0.0

        # Absolute Mode State
        self.prev_cursor_x: Optional[float] = None
        self.prev_cursor_y: Optional[float] = None

        # Cooldown Timestamps & Hysteresis State
        self.last_action_time = 0.0
        self.last_left_click_time = 0.0
        self.last_right_click_time = 0.0
        self.last_volume_time = 0.0

        self.left_click_held = False
        self.right_click_held = False

        # Visual Flash Feedback for Clicks
        self.click_flash_start = 0.0
        self.click_flash_finger = 8  # 8 for index, 12 for middle

        # Scroll Tracking State
        self.prev_scroll_y: Optional[float] = None

        # Telemetry
        self.latest_gesture = "Waiting..."
        self.latest_pinch_left = 1.0
        self.latest_pinch_right = 1.0
        self.latest_palm_size = 1.0
        self.latest_action = "None"
        self.action_history: List[Dict[str, str]] = []

    def update_settings(self, **kwargs):
        """Thread-safe dynamic parameter updates from Streamlit UI controls."""
        with self.lock:
            for k, v in kwargs.items():
                if hasattr(self, k):
                    if k == "tracking_mode":
                        setattr(self, k, str(v).lower())
                    else:
                        setattr(self, k, v)

    def process_bgr_frame(self, img: np.ndarray, detector_lock: Optional[threading.Lock] = None) -> np.ndarray:
        """
        Process a single BGR camera frame:
        1. Extract 21 3D landmarks via MediaPipe HandLandmarker.
        2. Compute palm_size = dist(lm[0], lm[9]) for scale-invariant distance normalization.
        3. Evaluate finger extension and pinch metrics in strict priority order.
        4. In Relative Trackpad mode, move cursor using delta (dx, dy) with clutching support.
        5. Render visual HUD, trackpad indicator, pointer reticle, and click flash feedback.
        """
        h, w = img.shape[:2]
        now = time.monotonic()

        # 1. MediaPipe Detection
        import mediapipe as mp
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        detection_result = None
        try:
            if detector_lock is not None:
                with detector_lock:
                    detection_result = self.detector.detect(mp_image)
            else:
                detection_result = self.detector.detect(mp_image)
        except Exception:
            detection_result = None

        has_hand = False
        hand = []
        lm_pixels = []

        if detection_result and detection_result.hand_landmarks:
            has_hand = True
            hand = detection_result.hand_landmarks[0]
            for lm in hand:
                lm_pixels.append((int(lm.x * w), int(lm.y * h)))

        active_gesture = "Waiting..."
        action_triggered = "none"
        pinch_left_ratio = 1.0
        pinch_right_ratio = 1.0
        palm_size = 0.20

        if has_hand and len(hand) >= 21:
            # 2. Scale-Invariant Baseline: Palm Size (Wrist lm[0] to Middle MCP lm[9])
            palm_size = euclidean_2d(hand[0], hand[9])
            if palm_size < 1e-5:
                palm_size = 1e-5

            # Finger extension checks (y decreases upward in normalized image coordinates)
            index_up  = hand[8].y < hand[6].y
            middle_up = hand[12].y < hand[10].y
            ring_up   = hand[16].y < hand[14].y
            pinky_up  = hand[20].y < hand[18].y
            four_fingers_curled = (not index_up) and (not middle_up) and (not ring_up) and (not pinky_up)

            # Normalized pinch distances
            pinch_left_ratio  = euclidean_2d(hand[8], hand[4]) / palm_size
            pinch_right_ratio = euclidean_2d(hand[12], hand[4]) / palm_size

            # Hysteresis release updates (prevent click spamming while held)
            if pinch_left_ratio > 0.42:
                self.left_click_held = False
            if pinch_right_ratio > 0.42:
                self.right_click_held = False

            # =================================================================
            # 3. Exact Gesture Detection Logic (Evaluated in Priority Order)
            # =================================================================

            # Priority 1: Stop / Freeze Mouse (Open Palm - all 4 fingers extended)
            if index_up and middle_up and ring_up and pinky_up:
                active_gesture = "Stop Mouse"
                self.cursor_state = "FROZEN"
                self.prev_scroll_y = None
                self._reset_clutch_anchor()

            # Priority 2: Left Click (Index-Thumb Pinch)
            elif pinch_left_ratio < self.pinch_threshold:
                active_gesture = "Left Click"
                self.cursor_state = "FROZEN"
                self.prev_scroll_y = None
                self._reset_clutch_anchor()
                if not self.left_click_held and (now - self.last_left_click_time) >= 0.35:
                    if self.actions_enabled:
                        try:
                            pyautogui.click(button="left")
                        except Exception:
                            pass
                    self.last_left_click_time = now
                    self.last_action_time = now
                    self.left_click_held = True
                    self.click_flash_start = now
                    self.click_flash_finger = 8
                    action_triggered = "Left Click"
                    self._record_action("Left Click", active_gesture)

            # Priority 3: Right Click (Middle-Thumb Pinch)
            elif pinch_right_ratio < self.pinch_threshold and not (pinch_left_ratio < self.pinch_threshold):
                active_gesture = "Right Click"
                self.cursor_state = "FROZEN"
                self.prev_scroll_y = None
                self._reset_clutch_anchor()
                if not self.right_click_held and (now - self.last_right_click_time) >= 0.45:
                    if self.actions_enabled:
                        try:
                            pyautogui.click(button="right")
                        except Exception:
                            pass
                    self.last_right_click_time = now
                    self.last_action_time = now
                    self.right_click_held = True
                    self.click_flash_start = now
                    self.click_flash_finger = 12
                    action_triggered = "Right Click"
                    self._record_action("Right Click", active_gesture)

            # Priority 4: Scroll (Two Fingers Up: Index & Middle up, Ring & Pinky curled)
            elif index_up and middle_up and (not ring_up) and (not pinky_up):
                active_gesture = "Scroll"
                self.cursor_state = "FROZEN"
                self._reset_clutch_anchor()
                curr_scroll_y = (hand[8].y + hand[12].y) / 2.0
                if self.prev_scroll_y is None:
                    self.prev_scroll_y = curr_scroll_y
                else:
                    dy = curr_scroll_y - self.prev_scroll_y
                    if abs(dy) > 0.008:
                        # Moving fingers up (dy < 0) -> scroll up (+); moving down -> scroll down (-)
                        scroll_amount = int(-dy * self.scroll_speed)
                        if self.actions_enabled:
                            try:
                                pyautogui.scroll(scroll_amount)
                            except Exception:
                                pass
                        action_triggered = f"Scroll ({scroll_amount:+d})"
                        self.last_action_time = now
                        self.prev_scroll_y = curr_scroll_y

            # Priority 5: Volume Up / Volume Down (Strict Thumbs Up / Down)
            elif four_fingers_curled and (euclidean_2d(hand[4], hand[5]) / palm_size > 0.45):
                self.cursor_state = "FROZEN"
                self.prev_scroll_y = None
                self._reset_clutch_anchor()
                # Volume Up: Thumb pointing up clearly above MCPs
                if (hand[4].y < hand[3].y < hand[2].y) and (hand[4].y < hand[5].y - 0.05):
                    active_gesture = "Volume Up"
                    if (now - self.last_volume_time) >= 0.25:
                        if self.actions_enabled:
                            try:
                                pyautogui.press("volumeup")
                            except Exception:
                                pass
                        self.last_volume_time = now
                        self.last_action_time = now
                        action_triggered = "Volume Up"
                        self._record_action("Volume Up", active_gesture)
                # Volume Down: Thumb pointing down clearly below MCPs
                elif (hand[4].y > hand[3].y > hand[2].y) and (hand[4].y > hand[5].y + 0.05):
                    active_gesture = "Volume Down"
                    if (now - self.last_volume_time) >= 0.25:
                        if self.actions_enabled:
                            try:
                                pyautogui.press("volumedown")
                            except Exception:
                                pass
                        self.last_volume_time = now
                        self.last_action_time = now
                        action_triggered = "Volume Down"
                        self._record_action("Volume Down", active_gesture)
                else:
                    active_gesture = "Thumb Ready"

            # Priority 6: Move Mouse (Index Finger Up Only)
            elif index_up and (not middle_up) and (not ring_up) and (not pinky_up):
                self.prev_scroll_y = None
                if pinch_left_ratio < 0.45:
                    # Anti-Drift Lock: User is preparing to pinch, lock cursor immediately!
                    active_gesture = "Pinching (Cursor Locked)"
                    self.cursor_state = "FROZEN"
                    self._reset_clutch_anchor()
                else:
                    active_gesture = "Move Mouse"
                    self.cursor_state = "MOVING"

                    lm8 = hand[8]
                    # Natural mirror mapping: moving hand right increases norm_x
                    norm_x = lm8.x if self.mirror_x else (1.0 - lm8.x)
                    norm_y = lm8.y

                    if self.tracking_mode == "relative":
                        # =========================================================
                        # Relative Trackpad ("Clutching") Navigation
                        # =========================================================
                        if self.prev_index_pos is None:
                            # Anchor frame: sync with live OS cursor if actions are active
                            if self.actions_enabled:
                                try:
                                    curr_os_x, curr_os_y = pyautogui.position()
                                    self.cursor_x = float(curr_os_x)
                                    self.cursor_y = float(curr_os_y)
                                except Exception:
                                    pass
                            self.prev_index_pos = (norm_x, norm_y)
                            self.smooth_dx = 0.0
                            self.smooth_dy = 0.0
                            self.current_screen_pos = (int(self.cursor_x), int(self.cursor_y))
                            # Zero cursor movement on anchor frame!
                        else:
                            raw_dx = norm_x - self.prev_index_pos[0]
                            raw_dy = norm_y - self.prev_index_pos[1]
                            self.prev_index_pos = (norm_x, norm_y)

                            # Micro-jitter deadzone (< 0.0025 in normalized coordinates)
                            if math.hypot(raw_dx, raw_dy) < 0.0025:
                                raw_dx = 0.0
                                raw_dy = 0.0

                            # EMA smoothing on delta
                            self.smooth_dx = self.alpha * raw_dx + (1.0 - self.alpha) * self.smooth_dx
                            self.smooth_dy = self.alpha * raw_dy + (1.0 - self.alpha) * self.smooth_dy

                            # Sensitivity & gentle pointer acceleration
                            speed = math.hypot(self.smooth_dx, self.smooth_dy)
                            accel = (1.0 + min(speed * 18.0, 1.5)) if self.use_acceleration else 1.0

                            self.cursor_x += self.smooth_dx * self.screen_w * self.sensitivity * accel
                            self.cursor_y += self.smooth_dy * self.screen_h * self.sensitivity * accel

                            # Safe screen boundary clamping to prevent pyautogui corner failsafe (0, 0)
                            self.cursor_x = float(np.clip(self.cursor_x, 2, self.screen_w - 3))
                            self.cursor_y = float(np.clip(self.cursor_y, 2, self.screen_h - 3))
                            self.current_screen_pos = (int(self.cursor_x), int(self.cursor_y))

                            if self.actions_enabled:
                                try:
                                    pyautogui.moveTo(int(self.cursor_x), int(self.cursor_y), _pause=False)
                                except Exception:
                                    pass
                    else:
                        # =========================================================
                        # Absolute (Screen Box) Mapping
                        # =========================================================
                        clamped_x = np.clip(norm_x, self.margin, 1.0 - self.margin)
                        clamped_y = np.clip(norm_y, self.margin, 1.0 - self.margin)

                        target_x = float(np.interp(clamped_x, [self.margin, 1.0 - self.margin], [0, self.screen_w]))
                        target_y = float(np.interp(clamped_y, [self.margin, 1.0 - self.margin], [0, self.screen_h]))

                        target_x = np.clip(target_x, 2, self.screen_w - 3)
                        target_y = np.clip(target_y, 2, self.screen_h - 3)

                        if self.prev_cursor_x is None:
                            curr_x = target_x
                            curr_y = target_y
                        else:
                            curr_x = self.alpha * target_x + (1.0 - self.alpha) * self.prev_cursor_x
                            curr_y = self.alpha * target_y + (1.0 - self.alpha) * self.prev_cursor_y

                        self.prev_cursor_x = curr_x
                        self.prev_cursor_y = curr_y
                        self.cursor_x = curr_x
                        self.cursor_y = curr_y
                        self.current_screen_pos = (int(curr_x), int(curr_y))

                        if self.actions_enabled:
                            try:
                                pyautogui.moveTo(int(curr_x), int(curr_y), _pause=False)
                            except Exception:
                                pass
            else:
                active_gesture = "Idle / Neutral"
                self.cursor_state = "IDLE"
                self.prev_scroll_y = None
                self._reset_clutch_anchor()
        else:
            self.cursor_state = "IDLE"
            self.prev_scroll_y = None
            self.left_click_held = False
            self.right_click_held = False
            self._reset_clutch_anchor()

        # 4. Update Thread-Safe Telemetry
        with self.lock:
            self.latest_gesture = active_gesture
            self.latest_pinch_left = pinch_left_ratio
            self.latest_pinch_right = pinch_right_ratio
            self.latest_palm_size = palm_size
            if action_triggered != "none":
                self.latest_action = action_triggered

        # 5. Visual Overlays & Feedbacks
        self._draw_overlays(img, w, h, lm_pixels, has_hand, active_gesture, pinch_left_ratio, pinch_right_ratio, now)

        return img

    def _reset_clutch_anchor(self):
        """Reset relative trackpad anchor and momentum buffer on non-moving states."""
        self.prev_index_pos = None
        self.smooth_dx = 0.0
        self.smooth_dy = 0.0
        self.prev_cursor_x = None
        self.prev_cursor_y = None

    def _record_action(self, action_desc: str, gesture: str):
        """Append an event to the internal action history list."""
        with self.lock:
            self.action_history.append({
                "time": time.strftime("%H:%M:%S"),
                "gesture": gesture,
                "action": action_desc,
            })
            if len(self.action_history) > 10:
                self.action_history.pop(0)

    def _draw_overlays(
        self, img: np.ndarray, w: int, h: int, lm_pixels: List[Tuple[int, int]],
        has_hand: bool, active_gesture: str, pinch_left: float, pinch_right: float, now: float
    ):
        """Render active tracking boundary box, hand skeleton, pointer reticle, click flashes, and HUD."""
        # 1. Active Cursor Box (Absolute Mode) or Clutching Trackpad Indicator (Relative Mode)
        if self.tracking_mode == "absolute":
            bx1 = int(w * self.margin)
            by1 = int(h * self.margin)
            bx2 = int(w * (1.0 - self.margin))
            by2 = int(h * (1.0 - self.margin))

            box_color = (0, 200, 255) if self.cursor_state == "MOVING" else (60, 60, 70)
            cv2.rectangle(img, (bx1, by1), (bx2, by2), box_color, 2)
            cv2.putText(
                img, "ABSOLUTE ACTIVE ZONE", (bx1 + 8, by1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, box_color, 1, cv2.LINE_AA,
            )
        else:
            mode_color = (0, 255, 100) if self.cursor_state == "MOVING" else (0, 200, 255)
            cv2.putText(
                img, "TRACKPAD MODE (CLUTCHING ACTIVE)", (14, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, mode_color, 1, cv2.LINE_AA,
            )

        # 2. Hand Skeleton
        if has_hand and len(lm_pixels) >= 21:
            for p1, p2 in HAND_CONNECTIONS:
                if p1 < len(lm_pixels) and p2 < len(lm_pixels):
                    cv2.line(img, lm_pixels[p1], lm_pixels[p2], (0, 220, 255), 2)
            for px, py in lm_pixels:
                cv2.circle(img, (px, py), 4, (0, 255, 128), -1)

            # 3. Pointer Indicator on Landmark 8 (Index Fingertip)
            px8, py8 = lm_pixels[8]
            if self.cursor_state == "MOVING":
                # Bright green reticle when moving
                cv2.circle(img, (px8, py8), 14, (0, 255, 100), 2)
                cv2.circle(img, (px8, py8), 4, (0, 255, 100), -1)
                cv2.line(img, (px8 - 18, py8), (px8 + 18, py8), (0, 255, 100), 1)
                cv2.line(img, (px8, py8 - 18), (px8, py8 + 18), (0, 255, 100), 1)
            elif self.cursor_state == "FROZEN":
                # Orange indicator when frozen / preparing click
                cv2.circle(img, (px8, py8), 10, (0, 165, 255), 2)
                cv2.circle(img, (px8, py8), 4, (0, 165, 255), -1)

            # 4. Bright Click Flash Ring (between Thumb 4 and Index 8 or Middle 12)
            if (now - self.click_flash_start) < 0.30:
                target_f = self.click_flash_finger
                if target_f < len(lm_pixels):
                    mid_x = (lm_pixels[4][0] + lm_pixels[target_f][0]) // 2
                    mid_y = (lm_pixels[4][1] + lm_pixels[target_f][1]) // 2
                    cv2.circle(img, (mid_x, mid_y), 24, (0, 255, 255), 4)      # Bright yellow ring
                    cv2.circle(img, (mid_x, mid_y), 8, (0, 60, 255), -1)       # Red core
                    cv2.line(img, lm_pixels[4], lm_pixels[target_f], (0, 255, 255), 3)

        # 5. Semi-Transparent Top HUD Banner
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, 75), (15, 15, 20), -1)
        cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

        with self.lock:
            gesture = self.latest_gesture
            action  = self.latest_action
            c_state = self.cursor_state
            c_pos   = self.current_screen_pos

        # Cursor State Pill
        state_color = (0, 255, 100) if c_state == "MOVING" else (
            (0, 165, 255) if c_state == "FROZEN" else (140, 140, 140)
        )
        cv2.putText(
            img, f"[{c_state}]", (14, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, state_color, 2, cv2.LINE_AA,
        )

        # OS Control status indicator
        os_text = "OS MOUSE: ON" if self.actions_enabled else "OS MOUSE: MUTED"
        os_color = (0, 255, 100) if self.actions_enabled else (0, 100, 255)
        cv2.putText(
            img, os_text, (14, 48),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, os_color, 1, cv2.LINE_AA,
        )

        # Recognized Gesture Display
        meta = MOUSE_GESTURE_META.get(gesture, {})
        icon = meta.get("icon", "✋")
        g_text = f"{icon} {gesture}"
        g_color = meta.get("color", (0, 255, 220))
        cv2.putText(
            img, g_text, (140, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.60, g_color, 2, cv2.LINE_AA,
        )

        # Live Pinch Metrics, Screen Coordinates & Tracking Mode
        mode_str = "TRACKPAD" if self.tracking_mode == "relative" else "ABSOLUTE"
        metrics_text = f"Pinch L: {pinch_left:.2f} (trig: {self.pinch_threshold:.2f})  |  Pos: ({c_pos[0]}, {c_pos[1]})  |  [{mode_str}]"
        cv2.putText(
            img, metrics_text, (140, 48),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 190, 190), 1, cv2.LINE_AA,
        )

        # Action flash message (recent 1.5 seconds)
        if (now - self.last_action_time) < 1.5 and action != "None":
            cv2.putText(
                img, f">> {action}", (14, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 240, 255), 1, cv2.LINE_AA,
            )
