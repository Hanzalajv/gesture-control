"""
cursor_engine.py - High-Performance Pure-ML Virtual Mouse & Cursor Controller

Features:
1. Pure NumPy MLP forward pass for the custom 19,527-parameter model (< 0.1 ms latency).
2. Zero rule-based gesture classification: gestures are 100% determined by ML inference.
3. 3-frame temporal probability smoothing (denoising).
4. Velocity-adaptive EMA smoothing (alpha in [0.18, 0.72]) with 1.5 px deadzone.
5. Anti-drift click lock and zero-jump clutch anchor mechanics.
6. Cloud-safe PyAutoGUI execution with zero-latency configuration.
"""

import collections
import json
import math
import os
import threading
import time
from typing import Dict, List, Optional, Tuple, Union

import cv2
import mediapipe as mp
import numpy as np

# ---------------------------------------------------------------------------
# Zero-Delay PyAutoGUI Configuration with Cloud Safety
# ---------------------------------------------------------------------------
try:
    import pyautogui
    pyautogui.PAUSE = 0
    pyautogui.MINIMUM_DURATION = 0
    pyautogui.MINIMUM_SLEEP = 0
    pyautogui.FAILSAFE = False
    HAS_PYAUTOGUI = True
except Exception:
    HAS_PYAUTOGUI = False

from mouse_landmark_utils import (
    GESTURE_CLASSES,
    HAND_CONNECTIONS,
    IDX_TO_LABEL,
    LABEL_TO_IDX,
    NUM_CLASSES,
    draw_hand_skeleton,
    normalize_landmarks,
)

# Visual Metadata for 7 Mode 2 Gestures
FEATURE_DIM: int = 63  # 21 landmarks * 3 (x, y, z)
SENSITIVITY_PROFILES: Dict[str, Dict[str, float]] = {
    "Precision": {"sensitivity": 1.15, "deadzone_px": 2.2},
    "Balanced":  {"sensitivity": 1.80, "deadzone_px": 1.5},
    "Fast":      {"sensitivity": 2.65, "deadzone_px": 1.0},
}
MOUSE_GESTURE_META: Dict[str, Dict] = {
    "Move Mouse":   {"icon": "🖱️", "desc": "Cursor Active",     "color": (0, 255, 100)},
    "Stop Mouse":   {"icon": "🛑", "desc": "Cursor Frozen",     "color": (0, 165, 255)},
    "Left Click":   {"icon": "👆", "desc": "Left Click",        "color": (0, 240, 255)},
    "Right Click":  {"icon": "✌️", "desc": "Right Click",       "color": (255, 100, 255)},
    "Scroll":       {"icon": "📜", "desc": "Scroll Active",     "color": (100, 200, 255)},
    "Volume Up":    {"icon": "🔊", "desc": "Volume Up",         "color": (0, 230, 255)},
    "Volume Down":  {"icon": "🔉", "desc": "Volume Down",       "color": (0, 180, 255)},
}


# ---------------------------------------------------------------------------
# Pure NumPy MLP Classifier (< 0.1 ms Forward Pass, 19,527 Parameters)
# ---------------------------------------------------------------------------
class NumPyMLPClassifier:
    """
    Evaluates the 4-layer Keras MLP architecture in pure NumPy without TensorFlow
    runtime/graph execution overhead (~0.05 ms vs ~45 ms per frame).

    Exact architecture:
    Dense 1 (63 -> 128, ReLU) + BatchNorm 1 (eps=1e-3)
    Dense 2 (128 -> 64, ReLU) + BatchNorm 2 (eps=1e-3)
    Dense 3 (64 -> 32, ReLU)
    Dense 4 (32 -> 7, Softmax)
    Total parameters: exactly 19,527.
    """

    def __init__(
        self,
        weights_path: str = "mouse_model_custom_weights.npz",
        mapping_path: str = "mouse_label_mapping_custom.json",
        eps: float = 1e-3,
    ):
        self.weights_path = weights_path
        self.mapping_path = mapping_path
        self.eps = eps

        # Label Mappings
        self.idx_to_label: Dict[int, str] = dict(IDX_TO_LABEL)
        self.label_to_idx: Dict[str, int] = dict(LABEL_TO_IDX)
        if os.path.exists(mapping_path):
            try:
                with open(mapping_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if "idx_to_label" in data:
                        self.idx_to_label = {int(k): v for k, v in data["idx_to_label"].items()}
                    if "label_to_idx" in data:
                        self.label_to_idx = {k: int(v) for k, v in data["label_to_idx"].items()}
            except Exception:
                pass

        # Load Weights
        self.loaded = False
        self.num_classes = len(self.idx_to_label)
        self._load_weights(weights_path)

    def _load_weights(self, weights_path: str) -> None:
        if not os.path.exists(weights_path):
            return

        data = np.load(weights_path)
        # 16 Weight arrays for 19,527 parameters
        self.w0 = data["arr_0"].astype(np.float32)       # (63, 128)
        self.b0 = data["arr_1"].astype(np.float32)       # (128,)
        gamma1 = data["arr_2"].astype(np.float32)        # (128,)
        beta1 = data["arr_3"].astype(np.float32)         # (128,)
        mean1 = data["arr_4"].astype(np.float32)         # (128,)
        var1 = data["arr_5"].astype(np.float32)          # (128,)

        self.w1 = data["arr_6"].astype(np.float32)       # (128, 64)
        self.b1 = data["arr_7"].astype(np.float32)       # (64,)
        gamma2 = data["arr_8"].astype(np.float32)        # (64,)
        beta2 = data["arr_9"].astype(np.float32)         # (64,)
        mean2 = data["arr_10"].astype(np.float32)        # (64,)
        var2 = data["arr_11"].astype(np.float32)         # (64,)

        self.w2 = data["arr_12"].astype(np.float32)      # (64, 32)
        self.b2 = data["arr_13"].astype(np.float32)      # (32,)
        self.w3 = data["arr_14"].astype(np.float32)      # (32, 7)
        self.b3 = data["arr_15"].astype(np.float32)      # (7,)

        # Precompute fused BatchNorm scale and offset for maximum inference speed
        self.inv_std1 = gamma1 / np.sqrt(var1 + self.eps)
        self.b_hat1 = beta1 - mean1 * self.inv_std1

        self.inv_std2 = gamma2 / np.sqrt(var2 + self.eps)
        self.b_hat2 = beta2 - mean2 * self.inv_std2

        self.loaded = True

    def count_parameters(self) -> int:
        """Returns total parameter count across all 16 weight tensors."""
        if not self.loaded:
            return 0
        return (
            self.w0.size + self.b0.size + (self.inv_std1.size * 4) +
            self.w1.size + self.b1.size + (self.inv_std2.size * 4) +
            self.w2.size + self.b2.size +
            self.w3.size + self.b3.size
        )

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """
        Pure NumPy forward pass.
        Args:
            x: Flattened normalized feature vector of shape (63,) or (N, 63).
        Returns:
            Softmax probability distribution of shape (7,) or (N, 7).
        """
        if not self.loaded:
            return np.ones(self.num_classes, dtype=np.float32) / self.num_classes

        # Layer 1: Dense 128 (ReLU) + BatchNorm
        z1 = np.maximum(0.0, np.dot(x, self.w0) + self.b0) * self.inv_std1 + self.b_hat1

        # Layer 2: Dense 64 (ReLU) + BatchNorm
        z2 = np.maximum(0.0, np.dot(z1, self.w1) + self.b1) * self.inv_std2 + self.b_hat2

        # Layer 3: Dense 32 (ReLU)
        z3 = np.maximum(0.0, np.dot(z2, self.w2) + self.b2)

        # Layer 4: Dense 7 (Softmax with numerical stability)
        logits = np.dot(z3, self.w3) + self.b3
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exp_vals = np.exp(shifted)
        return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)

    def predict(self, x: np.ndarray) -> Tuple[int, str, float, np.ndarray]:
        """
        Returns:
            Tuple of (class_index, class_name, confidence, full_probabilities_vector)
        """
        probs = self.predict_proba(x)
        if probs.ndim == 2:
            probs = probs[0]
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        label = self.idx_to_label.get(idx, "Unknown")
        return idx, label, conf, probs

    def warmup(self) -> None:
        """Run a single forward pass with dummy zeros to prime caches and verify functionality."""
        dummy = np.zeros(FEATURE_DIM, dtype=np.float32)
        _ = self.predict_proba(dummy)


def load_mouse_model(
    weights_path: str = "mouse_model_custom_weights.npz",
    mapping_path: str = "mouse_label_mapping_custom.json",
    **kwargs,
) -> NumPyMLPClassifier:
    """Factory helper creating the pure NumPy MLP classifier."""
    return NumPyMLPClassifier(weights_path=weights_path, mapping_path=mapping_path)


# ---------------------------------------------------------------------------
# Mode 2 Cursor Engine (Smoothness, Latency, & Denoising Optimized)
# ---------------------------------------------------------------------------
class CursorEngine:
    """
    Mode 2 Virtual Mouse & Cursor Controller:
    - 100% Real ML inference via pure NumPy 19,527-parameter MLP (< 0.1 ms).
    - 3-frame probability smoothing for noise rejection.
    - Velocity-adaptive EMA smoothing (alpha in [0.18, 0.72]) with 1.5 px deadzone.
    - Anti-drift click freeze and zero-jump clutch anchor mechanics.
    """

    def __init__(
        self,
        model=None,
        mapping=None,
        weights_path: str = "mouse_model_custom_weights.npz",
        mapping_path: str = "mouse_label_mapping_custom.json",
        detector=None,
        actions_enabled: bool = True,
        sensitivity: float = 1.8,
        deadzone_px: float = 1.5,
        confidence_threshold: float = 0.72,
        scroll_speed: float = 1200.0,
        mirror_x: bool = True,
        tracking_mode: str = "relative",
        alpha: float = 0.35,
        margin: float = 0.15,
        use_acceleration: bool = True,
        enable_hotkey: bool = True,
        enable_drag: bool = False,
        **kwargs,
    ):
        self.lock = threading.RLock()

        # ML Model & Detector
        if model is not None:
            self.model = model
        else:
            self.model = NumPyMLPClassifier(weights_path=weights_path, mapping_path=mapping_path)
        self.detector = detector
        label_to_idx = getattr(self.model, "label_to_idx", {})
        self.left_click_idx = label_to_idx.get("Left Click", 2)
        self.right_click_idx = label_to_idx.get("Right Click", 3)
        self.scroll_idx = label_to_idx.get("Scroll", 4)

        # Core Tunables
        self.actions_enabled = bool(actions_enabled)
        self.enable_drag = bool(enable_drag)                      # Opt-in Pinch-and-Hold Drag (default OFF)
        self.sensitivity = float(sensitivity)                     # Cursor speed multiplier [0.8, 3.5]
        self.deadzone_px = float(deadzone_px)                     # Suppress movements below this px threshold
        self.confidence_threshold = float(confidence_threshold)   # Minimum smoothed confidence for discrete actions
        self.scroll_speed = float(scroll_speed)                   # Continuous scroll multiplier
        self.mirror_x = bool(mirror_x)                            # Match natural mirrored movement
        self.tracking_mode = str(tracking_mode).lower()           # "relative" (default) or "absolute"
        self.alpha = float(alpha)
        self.margin = float(margin)
        self.use_acceleration = bool(use_acceleration)

        # Screen Geometry
        if HAS_PYAUTOGUI:
            try:
                self.screen_w, self.screen_h = pyautogui.size()
            except Exception:
                self.screen_w, self.screen_h = 1920, 1080
        else:
            self.screen_w, self.screen_h = 1920, 1080

        # Cursor State
        self.cursor_state = "IDLE"  # "MOVING", "FROZEN", "IDLE"
        self.cursor_x = float(self.screen_w // 2)
        self.cursor_y = float(self.screen_h // 2)
        self.current_screen_pos = (int(self.cursor_x), int(self.cursor_y))

        # Relative Trackpad ("Clutching") State
        self.prev_index_pos: Optional[Tuple[float, float]] = None
        self.smooth_dx = 0.0
        self.smooth_dy = 0.0
        self.pos_history = collections.deque(maxlen=6)

        # 3-Frame Probability Smoothing Buffer (Temporal Denoising)
        self.prob_history = collections.deque(maxlen=3)

        # Timers & Hysteresis
        self.last_action_time = 0.0
        self.last_left_click_time = 0.0
        self.last_right_click_time = 0.0
        self.last_volume_time = 0.0
        self.left_click_held = False
        self.right_click_held = False

        # Click-and-Drag & Double-Click State
        self.left_pinch_start_time: Optional[float] = None
        self.is_dragging: bool = False
        self._os_mouse_down: bool = False
        self.last_tap_time: float = 0.0
        self.last_tap_complete_time: float = -1.0
        self.last_left_release_time: float = -1.0
        self.muted_by_hotkey: bool = False

        # Visual Flash Feedback
        self.click_flash_start = 0.0
        self.click_flash_finger = 8

        # Continuous Scroll State
        self.prev_scroll_y: Optional[float] = None

        # Monotonic Video Timestamp Tracker
        self.last_timestamp_ms = 0

        # UI Telemetry
        self.latest_gesture = "Waiting..."
        self.latest_confidence = 0.0
        self.latest_raw_gesture = "Waiting..."
        self.latest_raw_confidence = 0.0
        self.latest_ml_gesture = "None"
        self.latest_ml_confidence = 0.0
        self.latest_pinch_left = 1.0
        self.latest_pinch_right = 1.0
        self.latest_probabilities = np.zeros(NUM_CLASSES, dtype=np.float32)
        self.latest_action = "None"
        self.action_history: List[Dict[str, str]] = []

        # Quick-Mute Hotkey Listener (F8)
        self._hotkey_stop = threading.Event()
        if enable_hotkey:
            self._start_hotkey_listener()

    def _start_hotkey_listener(self) -> None:
        """Start lightweight, non-blocking F8 quick-mute listener (Windows GetAsyncKeyState or pynput)."""
        try:
            if os.name == "nt":
                def _win_f8_loop():
                    try:
                        import ctypes
                        user32 = ctypes.windll.user32
                        was_down = False
                        while not self._hotkey_stop.is_set():
                            is_down = bool(user32.GetAsyncKeyState(0x77) & 0x8000)
                            if is_down and not was_down:
                                self.toggle_mute()
                            was_down = is_down
                            time.sleep(0.04)
                    except Exception:
                        pass

                t = threading.Thread(target=_win_f8_loop, daemon=True)
                t.start()
            else:
                from pynput import keyboard

                def _on_press(key):
                    try:
                        if key == keyboard.Key.f8:
                            self.toggle_mute()
                    except Exception:
                        pass

                listener = keyboard.Listener(on_press=_on_press)
                listener.daemon = True
                listener.start()
                self._pynput_listener = listener
        except Exception:
            pass

    def toggle_mute(self) -> bool:
        """Toggle OS mouse actuation on/off (F8 global kill-switch) with drag safety release."""
        with self.lock:
            self.actions_enabled = not self.actions_enabled
            self.muted_by_hotkey = not self.actions_enabled
            if not self.actions_enabled:
                if self.is_dragging:
                    self._release_drag(time.monotonic(), self.latest_gesture)
                self.left_pinch_start_time = None
                self.latest_action = "OS Mouse Muted [F8]"
            else:
                self.latest_action = "OS Mouse Resumed [F8]"
            return self.actions_enabled

    def update_settings(self, **kwargs) -> None:
        """Thread-safe parameter update from Streamlit UI controls."""
        with self.lock:
            for k, v in kwargs.items():
                if hasattr(self, k):
                    if k == "tracking_mode":
                        setattr(self, k, str(v).lower())
                    elif k == "enable_drag":
                        new_val = bool(v)
                        if not new_val and self.is_dragging:
                            self._release_drag(time.monotonic(), self.latest_gesture)
                        if not new_val:
                            self.left_pinch_start_time = None
                        self.enable_drag = new_val
                    elif k == "actions_enabled":
                        new_val = bool(v)
                        if not new_val and self.actions_enabled and self.is_dragging:
                            self._release_drag(time.monotonic(), self.latest_gesture)
                            self.left_pinch_start_time = None
                        self.actions_enabled = new_val
                        if new_val:
                            self.muted_by_hotkey = False
                    else:
                        setattr(self, k, v)

    def _reset_clutch_anchor(self) -> None:
        """Resets the relative tracking anchor so re-entering Move Mouse never causes a cursor jump."""
        self.prev_index_pos = None
        self.smooth_dx = 0.0
        self.smooth_dy = 0.0

    def _execute_click_with_rollback(
        self,
        button: str,
        finger_idx: int,
        action_name: str,
        active_gesture: str,
        now: float,
    ) -> str:
        """Roll back cursor to pre-pinch position from pos_history before executing click."""
        if len(self.pos_history) > 0:
            rollback_x, rollback_y = self.pos_history[0]
            self.cursor_x, self.cursor_y = float(rollback_x), float(rollback_y)
            self.current_screen_pos = (int(rollback_x), int(rollback_y))
            if self.actions_enabled and HAS_PYAUTOGUI:
                try:
                    pyautogui.moveTo(int(rollback_x), int(rollback_y), _pause=False)
                except Exception:
                    pass

        if self.actions_enabled and HAS_PYAUTOGUI:
            try:
                pyautogui.click(button=button)
            except Exception:
                pass

        self.last_action_time = now
        self.click_flash_start = now
        self.click_flash_finger = finger_idx
        self._record_action(action_name, active_gesture)
        return action_name

    def _start_drag_with_rollback(self, now: float, active_gesture: str) -> str:
        """Snap back to pre-pinch rollback position and press left mouse button to begin drag."""
        if len(self.pos_history) > 0:
            rollback_x, rollback_y = self.pos_history[0]
            self.cursor_x, self.cursor_y = float(rollback_x), float(rollback_y)
            self.current_screen_pos = (int(rollback_x), int(rollback_y))
            if self.actions_enabled and HAS_PYAUTOGUI:
                try:
                    pyautogui.moveTo(int(rollback_x), int(rollback_y), _pause=False)
                except Exception:
                    pass

        if self.actions_enabled and HAS_PYAUTOGUI:
            try:
                pyautogui.mouseDown(button="left")
                self._os_mouse_down = True
            except Exception:
                pass

        self.is_dragging = True
        self.cursor_state = "DRAGGING"
        self.last_action_time = now
        self.click_flash_start = now
        self.click_flash_finger = 8
        self._record_action("Drag Started", active_gesture)
        return "Drag Started"

    def _release_drag(self, now: float, active_gesture: str) -> str:
        """Safely release left mouse button when exiting a drag state."""
        if HAS_PYAUTOGUI and self._os_mouse_down:
            try:
                pyautogui.mouseUp(button="left")
            except Exception:
                pass
            self._os_mouse_down = False

        self.is_dragging = False
        self.left_pinch_start_time = None
        self.last_action_time = now
        self._record_action("Drag Released", active_gesture)
        return "Drag Released"

    def _execute_tap_with_rollback(self, now: float, active_gesture: str) -> str:
        """Execute Single or Double Left-Click after snapping back to pre-pinch rollback position."""
        if len(self.pos_history) > 0:
            rollback_x, rollback_y = self.pos_history[0]
            self.cursor_x, self.cursor_y = float(rollback_x), float(rollback_y)
            self.current_screen_pos = (int(rollback_x), int(rollback_y))
            if self.actions_enabled and HAS_PYAUTOGUI:
                try:
                    pyautogui.moveTo(int(rollback_x), int(rollback_y), _pause=False)
                except Exception:
                    pass

        is_double = self.last_tap_time > 0.0 and (0.15 <= (now - self.last_tap_time) <= 0.90)
        if is_double:
            if self.actions_enabled and HAS_PYAUTOGUI:
                try:
                    pyautogui.doubleClick(button="left")
                except Exception:
                    pass
            self.last_tap_time = 0.0
            action_name = "Double Click"
        else:
            if self.actions_enabled and HAS_PYAUTOGUI:
                try:
                    pyautogui.click(button="left")
                except Exception:
                    pass
            self.last_tap_time = now
            action_name = "Left Click"

        self.last_left_click_time = now
        self.last_action_time = now
        self.click_flash_start = now
        self.click_flash_finger = 8
        self._record_action(action_name, active_gesture)
        return action_name

    def _move_cursor_with_palm(self, hand: List, record_history: bool = True) -> None:
        """Update cursor using hand[9] palm center and velocity-adaptive EMA smoothing."""
        lm9 = hand[9]
        norm_x = lm9.x if self.mirror_x else (1.0 - lm9.x)
        norm_y = lm9.y

        if self.tracking_mode == "relative":
            if self.prev_index_pos is None:
                # Clutch Anchor Frame: Sync live cursor with zero jump
                if self.actions_enabled and HAS_PYAUTOGUI:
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
                if record_history:
                    self.pos_history.append((self.cursor_x, self.cursor_y))
            else:
                raw_dx = norm_x - self.prev_index_pos[0]
                raw_dy = norm_y - self.prev_index_pos[1]
                self.prev_index_pos = (norm_x, norm_y)

                # Convert normalized displacement to screen pixels
                px_dx = raw_dx * self.screen_w * self.sensitivity
                px_dy = raw_dy * self.screen_h * self.sensitivity

                # Deadzone check: Suppress micro-jitter under deadzone_px (default 1.5 px)
                disp_magnitude = math.hypot(px_dx, px_dy)
                if disp_magnitude < self.deadzone_px:
                    px_dx = 0.0
                    px_dy = 0.0

                # Velocity-Adaptive EMA Smoothing:
                # Slow movement (speed <= 5 px) -> alpha = 0.18 (rock-steady precision)
                # Fast movement (speed >= 40 px) -> alpha = 0.72 (instant responsiveness)
                if disp_magnitude <= 5.0:
                    alpha = 0.18
                elif disp_magnitude >= 40.0:
                    alpha = 0.72
                else:
                    alpha = 0.18 + ((disp_magnitude - 5.0) / 35.0) * (0.72 - 0.18)

                self.smooth_dx = alpha * px_dx + (1.0 - alpha) * self.smooth_dx
                self.smooth_dy = alpha * px_dy + (1.0 - alpha) * self.smooth_dy

                self.cursor_x = float(np.clip(self.cursor_x + self.smooth_dx, 2, self.screen_w - 3))
                self.cursor_y = float(np.clip(self.cursor_y + self.smooth_dy, 2, self.screen_h - 3))
                self.current_screen_pos = (int(self.cursor_x), int(self.cursor_y))
                if record_history:
                    self.pos_history.append((self.cursor_x, self.cursor_y))

                if self.actions_enabled and HAS_PYAUTOGUI and (self.smooth_dx != 0.0 or self.smooth_dy != 0.0):
                    try:
                        pyautogui.moveTo(int(self.cursor_x), int(self.cursor_y), _pause=False)
                    except Exception:
                        pass
        else:
            # Absolute Mode Fallback
            target_x = float(np.clip(norm_x * self.screen_w, 2, self.screen_w - 3))
            target_y = float(np.clip(norm_y * self.screen_h, 2, self.screen_h - 3))
            self.cursor_x = 0.35 * target_x + 0.65 * self.cursor_x
            self.cursor_y = 0.35 * target_y + 0.65 * self.cursor_y
            self.current_screen_pos = (int(self.cursor_x), int(self.cursor_y))
            if record_history:
                self.pos_history.append((self.cursor_x, self.cursor_y))
            if self.actions_enabled and HAS_PYAUTOGUI:
                try:
                    pyautogui.moveTo(int(self.cursor_x), int(self.cursor_y), _pause=False)
                except Exception:
                    pass

    def _record_action(self, action_desc: str, gesture: str) -> None:
        with self.lock:
            self.action_history.append({
                "time": time.strftime("%H:%M:%S"),
                "gesture": gesture,
                "action": action_desc,
            })
            if len(self.action_history) > 10:
                self.action_history.pop(0)

    def process_bgr_frame(
        self,
        img: np.ndarray,
        detector_lock: Optional[threading.Lock] = None,
        timestamp_ms: Optional[int] = None,
    ) -> np.ndarray:
        """
        Process a single BGR camera frame:
        1. MediaPipe 3D Hand Landmark extraction.
        2. Normalization: wrist-centered, scaled by palm_size.
        3. Pure NumPy forward pass through the 19,527-parameter MLP (< 0.1 ms).
        4. 3-frame temporal probability smoothing.
        5. Gesture actuation (relative trackpad move, click lock, scroll, volume).
        6. Visual HUD and live probability bar meters.
        """
        h, w = img.shape[:2]
        now = time.monotonic()

        # Monotonically increasing millisecond timestamp for RunningMode.VIDEO
        if timestamp_ms is None:
            calc_ts = int(time.perf_counter() * 1000)
            if calc_ts <= self.last_timestamp_ms:
                calc_ts = self.last_timestamp_ms + 1
            self.last_timestamp_ms = calc_ts
            current_ts = calc_ts
        else:
            if timestamp_ms <= self.last_timestamp_ms:
                timestamp_ms = self.last_timestamp_ms + 1
            self.last_timestamp_ms = timestamp_ms
            current_ts = timestamp_ms

        # 1. MediaPipe Landmark Extraction
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        detection_result = None
        if self.detector is not None:
            try:
                # Check if detector is in RunningMode.VIDEO (supports detect_for_video)
                if hasattr(self.detector, "detect_for_video"):
                    if detector_lock is not None:
                        with detector_lock:
                            detection_result = self.detector.detect_for_video(mp_image, current_ts)
                    else:
                        detection_result = self.detector.detect_for_video(mp_image, current_ts)
                else:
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
        raw_gesture = "None"
        raw_conf = 0.0
        smoothed_conf = 0.0
        action_triggered = "none"
        probs = np.zeros(NUM_CLASSES, dtype=np.float32)
        pinch_l = 1.0
        pinch_r = 1.0

        just_completed_left = False

        if has_hand and len(hand) >= 21:
            # Scale-invariant pinch metrics for telemetry and HUD
            palm_size = float(np.hypot(hand[9].x - hand[0].x, hand[9].y - hand[0].y))
            if palm_size > 1e-4:
                pinch_l = float(np.hypot(hand[8].x - hand[4].x, hand[8].y - hand[4].y)) / palm_size
                pinch_r = float(np.hypot(hand[12].x - hand[4].x, hand[12].y - hand[4].y)) / palm_size

            # 2. Extract Normalized 63-D Landmark Features
            features = normalize_landmarks(hand)

            # 3. Pure NumPy Forward Pass (< 0.1 ms)
            raw_idx, raw_gesture, raw_conf, raw_probs = self.model.predict(features)

            # 4. 3-Frame Temporal Probability Smoothing (Denoising)
            self.prob_history.append(raw_probs)
            smoothed_probs = np.mean(self.prob_history, axis=0)
            smoothed_idx = int(np.argmax(smoothed_probs))
            smoothed_conf = float(smoothed_probs[smoothed_idx])
            active_gesture = self.model.idx_to_label.get(smoothed_idx, "Unknown")
            probs = smoothed_probs

            # Hysteresis Reset for Right Click
            if active_gesture != "Right Click" or smoothed_conf < 0.45:
                self.right_click_held = False

            # Safety Release if actions_enabled or enable_drag was toggled OFF while dragging
            if (not self.actions_enabled or not self.enable_drag) and self.is_dragging:
                action_triggered = self._release_drag(now, active_gesture)
                self.left_pinch_start_time = None

            # Instant Left Click Hysteresis Release + Anti-Bounce Timestamp
            if not self.enable_drag:
                if active_gesture != "Left Click" or smoothed_conf < 0.45:
                    if self.left_click_held:
                        self.left_click_held = False
                        self.last_left_release_time = now
                if self.left_pinch_start_time is not None and not self.is_dragging:
                    self.left_pinch_start_time = None
            else:
                self.left_click_held = False
                # Left Click Drag / Tap Release State Machine (when enable_drag=True)
                left_pinch_maintained = (
                    active_gesture == "Left Click"
                    and (
                        smoothed_conf >= 0.45
                        if (self.is_dragging or self.left_pinch_start_time is not None)
                        else smoothed_conf >= self.confidence_threshold
                    )
                )
                if not left_pinch_maintained:
                    if self.is_dragging:
                        action_triggered = self._release_drag(now, active_gesture)
                        just_completed_left = True
                    elif self.left_pinch_start_time is not None:
                        self.left_pinch_start_time = None
                        if (now - self.last_tap_complete_time) >= 0.15:
                            action_triggered = self._execute_tap_with_rollback(now, active_gesture)
                            self.last_tap_complete_time = now
                            just_completed_left = True

            # =================================================================
            # 5. ML-Driven Gesture Actuation (Zero Rule-Based Classification)
            # =================================================================

            # Priority A: Stop Mouse (Open Palm)
            if active_gesture == "Stop Mouse":
                self.cursor_state = "FROZEN"
                self.prev_scroll_y = None
                self.pos_history.clear()
                self._reset_clutch_anchor()

            # Priority B: Left Click (Instant Click by default, or Opt-In Drag when enable_drag=True)
            elif active_gesture == "Left Click":
                if not self.enable_drag:
                    # Default Instant Mode: fire immediately on pinch, never call mouseDown()
                    self.cursor_state = "FROZEN"
                    self.prev_scroll_y = None
                    self._reset_clutch_anchor()

                    if smoothed_conf >= self.confidence_threshold:
                        if not self.left_click_held and (now - self.last_left_release_time) >= 0.15:
                            action_triggered = self._execute_tap_with_rollback(now, active_gesture)
                            self.left_click_held = True
                else:
                    # Opt-in Drag Mode (0.85s hold threshold)
                    if self.is_dragging:
                        self.cursor_state = "DRAGGING"
                        self.prev_scroll_y = None
                        self._move_cursor_with_palm(hand, record_history=False)
                    else:
                        # Anti-Drift Click Lock: Freeze cursor while deciding between tap and hold
                        self.cursor_state = "FROZEN"
                        self.prev_scroll_y = None
                        self._reset_clutch_anchor()

                        if smoothed_conf >= self.confidence_threshold:
                            if self.left_pinch_start_time is None:
                                self.left_pinch_start_time = now
                            elif (now - self.left_pinch_start_time) > 0.85:
                                scroll_prob = float(raw_probs[self.scroll_idx]) if self.scroll_idx < len(raw_probs) else 0.0
                                if scroll_prob <= 0.20:
                                    action_triggered = self._start_drag_with_rollback(now, active_gesture)

            # Priority C: Right Click (Pinch Middle + Thumb)
            elif active_gesture == "Right Click":
                self.cursor_state = "FROZEN"
                self.prev_scroll_y = None
                self._reset_clutch_anchor()

                if smoothed_conf >= self.confidence_threshold:
                    if not self.right_click_held and (now - self.last_right_click_time) >= 0.45:
                        action_triggered = self._execute_click_with_rollback(
                            button="right",
                            finger_idx=12,
                            action_name="Right Click",
                            active_gesture=active_gesture,
                            now=now,
                        )
                        self.last_right_click_time = now
                        self.right_click_held = True

            # Priority D: Scroll (Two Fingers UP - Hard-Locked Against Drag/Selection)
            elif active_gesture == "Scroll":
                if self.is_dragging:
                    action_triggered = self._release_drag(now, active_gesture)
                self.left_pinch_start_time = None
                self.last_tap_time = 0.0
                self.cursor_state = "FROZEN"
                self._reset_clutch_anchor()

                curr_scroll_y = (hand[8].y + hand[12].y) / 2.0
                if self.prev_scroll_y is None:
                    self.prev_scroll_y = curr_scroll_y
                else:
                    dy = curr_scroll_y - self.prev_scroll_y
                    if abs(dy) > 0.008:
                        scroll_amount = int(-dy * self.scroll_speed)
                        if self.actions_enabled and HAS_PYAUTOGUI:
                            try:
                                pyautogui.scroll(scroll_amount)
                            except Exception:
                                pass
                        action_triggered = f"Scroll ({scroll_amount:+d})"
                        self.last_action_time = now
                        self.prev_scroll_y = curr_scroll_y

            # Priority E: Volume Up (Thumbs UP)
            elif active_gesture == "Volume Up":
                self.cursor_state = "FROZEN"
                self.prev_scroll_y = None
                self._reset_clutch_anchor()

                if smoothed_conf >= self.confidence_threshold:
                    if (now - self.last_volume_time) >= 0.15:
                        if self.actions_enabled and HAS_PYAUTOGUI:
                            try:
                                pyautogui.press("volumeup")
                            except Exception:
                                pass
                        self.last_volume_time = now
                        self.last_action_time = now
                        action_triggered = "Volume Up"
                        self._record_action("Volume Up", active_gesture)

            # Priority F: Volume Down (Thumbs DOWN)
            elif active_gesture == "Volume Down":
                self.cursor_state = "FROZEN"
                self.prev_scroll_y = None
                self._reset_clutch_anchor()

                if smoothed_conf >= self.confidence_threshold:
                    if (now - self.last_volume_time) >= 0.15:
                        if self.actions_enabled and HAS_PYAUTOGUI:
                            try:
                                pyautogui.press("volumedown")
                            except Exception:
                                pass
                        self.last_volume_time = now
                        self.last_action_time = now
                        action_triggered = "Volume Down"
                        self._record_action("Volume Down", active_gesture)

            # Priority G: Move Mouse (Index UP Only)
            elif active_gesture == "Move Mouse":
                self.prev_scroll_y = None

                if just_completed_left:
                    # Keep cursor steady on the exact click/release frame
                    self.cursor_state = "FROZEN"
                    self._reset_clutch_anchor()
                else:
                    # Early Pinch-Probability Braking (Pure ML Signal)
                    left_p = float(raw_probs[self.left_click_idx]) if self.left_click_idx < len(raw_probs) else 0.0
                    right_p = float(raw_probs[self.right_click_idx]) if self.right_click_idx < len(raw_probs) else 0.0
                    pinch_prob = max(left_p, right_p)

                    if pinch_prob > 0.20:
                        self.cursor_state = "FROZEN"
                        self._reset_clutch_anchor()
                    else:
                        self.cursor_state = "MOVING"
                        self._move_cursor_with_palm(hand, record_history=True)
            else:
                self.cursor_state = "IDLE"
                self.prev_scroll_y = None
                self._reset_clutch_anchor()
        else:
            # Auto-Pause on No Hand + Safe Drag Release
            if self.is_dragging:
                action_triggered = self._release_drag(now, "No Hand")
            self.left_pinch_start_time = None
            self.cursor_state = "PAUSED (NO HAND)"
            self.prev_scroll_y = None
            self.left_click_held = False
            self.right_click_held = False
            self.prob_history.clear()
            self.pos_history.clear()
            self._reset_clutch_anchor()

        # Update Thread-Safe Telemetry
        with self.lock:
            self.latest_gesture = active_gesture
            self.latest_confidence = smoothed_conf
            self.latest_raw_gesture = raw_gesture
            self.latest_raw_confidence = raw_conf
            self.latest_ml_gesture = raw_gesture
            self.latest_ml_confidence = raw_conf
            self.latest_pinch_left = pinch_l
            self.latest_pinch_right = pinch_r
            self.latest_probabilities = probs
            if action_triggered != "none":
                self.latest_action = action_triggered

        # 6. Render Overlays & HUD
        self._draw_overlays(img, w, h, lm_pixels, has_hand, active_gesture, smoothed_conf, probs, now)
        return img

    def _draw_overlays(
        self,
        img: np.ndarray,
        w: int,
        h: int,
        lm_pixels: List[Tuple[int, int]],
        has_hand: bool,
        active_gesture: str,
        confidence: float,
        probs: np.ndarray,
        now: float,
    ) -> None:
        """Renders live pointer reticle, skeleton, HUD, and probability meters."""
        # 1. Hand Skeleton
        if has_hand and len(lm_pixels) >= 21:
            for p1, p2 in HAND_CONNECTIONS:
                if p1 < len(lm_pixels) and p2 < len(lm_pixels):
                    cv2.line(img, lm_pixels[p1], lm_pixels[p2], (0, 220, 255), 2)
            for px, py in lm_pixels:
                cv2.circle(img, (px, py), 4, (0, 255, 128), -1)

            # 2. Reticle on Landmark 9 (Middle MCP / Palm Center)
            px9, py9 = lm_pixels[9]
            if self.cursor_state == "MOVING":
                cv2.circle(img, (px9, py9), 12, (0, 255, 100), 2)
                cv2.circle(img, (px9, py9), 3, (0, 255, 100), -1)
                cv2.line(img, (px9 - 16, py9), (px9 + 16, py9), (0, 255, 100), 1)
                cv2.line(img, (px9, py9 - 16), (px9, py9 + 16), (0, 255, 100), 1)
            elif self.cursor_state == "DRAGGING":
                cv2.circle(img, (px9, py9), 14, (255, 255, 0), 2)
                cv2.circle(img, (px9, py9), 4, (0, 255, 255), -1)
                cv2.line(img, (px9 - 16, py9), (px9 + 16, py9), (255, 255, 0), 1)
                cv2.line(img, (px9, py9 - 16), (px9, py9 + 16), (255, 255, 0), 1)
            elif self.cursor_state == "FROZEN":
                cv2.circle(img, (px9, py9), 10, (0, 165, 255), 2)
                cv2.circle(img, (px9, py9), 4, (0, 165, 255), -1)

            # 3. Click Flash Ring Feedback
            if (now - self.click_flash_start) < 0.25:
                target_f = self.click_flash_finger
                if target_f < len(lm_pixels):
                    mid_x = (lm_pixels[4][0] + lm_pixels[target_f][0]) // 2
                    mid_y = (lm_pixels[4][1] + lm_pixels[target_f][1]) // 2
                    cv2.circle(img, (mid_x, mid_y), 22, (0, 255, 255), 4)
                    cv2.circle(img, (mid_x, mid_y), 6, (0, 60, 255), -1)

        # 4. Semi-Transparent Top HUD Banner
        banner_h = min(75, h)
        roi = img[:banner_h, :]
        banner = np.full_like(roi, (15, 15, 20))
        cv2.addWeighted(banner, 0.75, roi, 0.25, 0, roi)

        with self.lock:
            gesture = self.latest_gesture
            conf = self.latest_confidence
            action = self.latest_action
            c_state = self.cursor_state
            c_pos = self.current_screen_pos

        # Cursor State Pill
        if c_state == "MOVING":
            state_color = (0, 255, 100)
        elif c_state == "DRAGGING":
            state_color = (255, 255, 0)
        elif c_state == "FROZEN":
            state_color = (0, 165, 255)
        else:
            state_color = (140, 140, 140)

        pill_scale = 0.46 if len(c_state) > 10 else 0.65
        right_col_x = 205 if len(c_state) > 10 else 155
        cv2.putText(
            img, f"[{c_state}]", (14, 25),
            cv2.FONT_HERSHEY_SIMPLEX, pill_scale, state_color, 2, cv2.LINE_AA,
        )

        # OS Control Status
        os_text = "OS MOUSE: ON" if (self.actions_enabled and HAS_PYAUTOGUI) else "OS MOUSE: MUTED [F8]"
        os_color = (0, 255, 100) if (self.actions_enabled and HAS_PYAUTOGUI) else (0, 100, 255)
        cv2.putText(
            img, os_text, (14, 48),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, os_color, 1, cv2.LINE_AA,
        )

        # Recognized Gesture Pill with Confidence
        meta = MOUSE_GESTURE_META.get(gesture, {})
        g_color = meta.get("color", (0, 255, 220))
        g_text = f"{gesture.upper()} ({conf*100:.1f}%)" if has_hand else "WAITING FOR HAND"
        cv2.putText(
            img, g_text, (right_col_x, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.58, g_color, 2, cv2.LINE_AA,
        )

        # Coordinates & Mode
        metrics_text = f"Pos: ({c_pos[0]}, {c_pos[1]})  |  Pure-ML 19,527-Param MLP (<0.1ms)"
        cv2.putText(
            img, metrics_text, (right_col_x, 48),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 190, 190), 1, cv2.LINE_AA,
        )

        # Action Flash Text / Hold-for-Drag Progress Hint
        if self.enable_drag and self.left_pinch_start_time is not None and not self.is_dragging:
            hold_elapsed = max(0.0, now - self.left_pinch_start_time)
            pct = min(100, int((hold_elapsed / 0.85) * 100))
            cv2.putText(
                img, f"HOLD FOR DRAG... ({pct}%)", (14, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA,
            )
        elif (now - self.last_action_time) < 1.5 and action != "None":
            cv2.putText(
                img, f">> {action}", (14, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 240, 255), 1, cv2.LINE_AA,
            )
