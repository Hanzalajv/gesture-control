import collections
import json
import os
import time
import threading
import cv2
import numpy as np
import pyautogui
import streamlit as st
import tensorflow as tf
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import av
from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    RTCConfiguration,
    WebRtcMode
)

# ---------------------------------------------------------
# PyAutoGUI Safety Settings
# ---------------------------------------------------------
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05

# ---------------------------------------------------------
# Constants & Hand Topology
# ---------------------------------------------------------
BUFFER_SIZE = 37
NUM_LANDMARKS = 21
NUM_COORDS = 63  # 21 * 3 (x, y, z)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index finger
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle finger
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring finger
    (13, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (0, 17)                                # Palm base
]

# Gesture to PyAutoGUI Action Mapping
GESTURE_ACTION_MAP = {
    "Swiping Left": {
        "description": "Previous Tab",
        "action": lambda: pyautogui.hotkey("ctrl", "shift", "tab"),
        "icon": "◀️"
    },
    "Swiping Right": {
        "description": "Next Tab",
        "action": lambda: pyautogui.hotkey("ctrl", "tab"),
        "icon": "▶️"
    },
    "Swiping Up": {
        "description": "Scroll Up",
        "action": lambda: pyautogui.scroll(300),
        "icon": "🔼"
    },
    "Swiping Down": {
        "description": "Scroll Down",
        "action": lambda: pyautogui.scroll(-300),
        "icon": "🔽"
    },
    "Thumb Up": {
        "description": "Press Enter",
        "action": lambda: pyautogui.press("enter"),
        "icon": "👍"
    },
    "Thumb Down": {
        "description": "Press Escape",
        "action": lambda: pyautogui.press("esc"),
        "icon": "👎"
    },
    "Stop Sign": {
        "description": "Pause / Play (Space)",
        "action": lambda: pyautogui.press("space"),
        "icon": "✋"
    },
    "Zooming In With Two Fingers": {
        "description": "Zoom In (Ctrl +)",
        "action": lambda: pyautogui.hotkey("ctrl", "+"),
        "icon": "🔍➕"
    },
    "Zooming Out With Two Fingers": {
        "description": "Zoom Out (Ctrl -)",
        "action": lambda: pyautogui.hotkey("ctrl", "-"),
        "icon": "🔍➖"
    },
    "Doing other things": {
        "description": "Idle / Ignore",
        "action": None,
        "icon": "💤"
    }
}

# ---------------------------------------------------------
# Resource Loading Functions (Cached)
# ---------------------------------------------------------
@st.cache_resource
def load_gesture_model():
    """Load the trained LSTM model (legacy format compatible with TF 2.13)."""
    candidates = ["gesture_model_legacy.h5", "gesture_model.h5"]
    for path in candidates:
        if os.path.exists(path):
            try:
                model = tf.keras.models.load_model(path)
                return model, path
            except Exception as e:
                continue
    raise FileNotFoundError("Could not find a valid gesture model .h5 file.")

@st.cache_resource
def load_label_mapping():
    """Load the label mapping JSON."""
    mapping_path = "label_mapping.json"
    if not os.path.exists(mapping_path):
        raise FileNotFoundError(f"Missing {mapping_path}")
    with open(mapping_path, "r") as f:
        data = json.load(f)
    return data["idx_to_label"]

@st.cache_resource
def init_hand_landmarker():
    """Initialize MediaPipe Hand Landmarker."""
    task_path = "hand_landmarker.task"
    if not os.path.exists(task_path):
        raise FileNotFoundError(f"Missing {task_path}")
    base_options = python.BaseOptions(model_asset_path=task_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        running_mode=vision.RunningMode.IMAGE
    )
    detector = vision.HandLandmarker.create_from_options(options)
    return detector

# ---------------------------------------------------------
# Video Processor for Streamlit-WebRTC
# ---------------------------------------------------------
class GestureVideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.buffer = collections.deque(maxlen=BUFFER_SIZE)
        self.hand_present_history = collections.deque(maxlen=BUFFER_SIZE)

        # Thread-safe telemetry state
        self.latest_gesture = "Waiting for input..."
        self.latest_confidence = 0.0
        self.latest_action = "None"
        self.last_action_time = 0.0
        self.hand_detected = False
        self.frame_count = 0
        self.action_history = []

        # Configurable settings
        self.confidence_threshold = 0.70
        self.cooldown_seconds = 1.5
        self.actions_enabled = True
        self.draw_overlay = True

        # Pre-load resources
        self.model, self.model_name = load_gesture_model()
        self.mapping = load_label_mapping()
        self.detector = init_hand_landmarker()

    def update_settings(self, threshold: float, cooldown: float, enabled: bool, overlay: bool):
        with self.lock:
            self.confidence_threshold = threshold
            self.cooldown_seconds = cooldown
            self.actions_enabled = enabled
            self.draw_overlay = overlay

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        # Flip horizontally for natural mirror feel
        img = cv2.flip(img, 1)
        h, w, _ = img.shape
        self.frame_count += 1

        # Convert to RGB for MediaPipe
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        try:
            detection_result = self.detector.detect(mp_image)
        except Exception:
            detection_result = None

        has_hand = False
        if detection_result and detection_result.hand_landmarks and len(detection_result.hand_landmarks) > 0:
            has_hand = True
            hand = detection_result.hand_landmarks[0]
            # 21 points * (x, y, z)
            coords = []
            landmark_pixel_coords = []
            for lm in hand:
                coords.extend([lm.x, lm.y, lm.z])
                landmark_pixel_coords.append((int(lm.x * w), int(lm.y * h)))
            frame_features = np.array(coords, dtype=np.float32)

            # Draw visual landmarks if overlay is enabled
            if self.draw_overlay:
                # Draw skeleton connections
                for p1_idx, p2_idx in HAND_CONNECTIONS:
                    if p1_idx < len(landmark_pixel_coords) and p2_idx < len(landmark_pixel_coords):
                        cv2.line(img, landmark_pixel_coords[p1_idx], landmark_pixel_coords[p2_idx], (0, 230, 255), 2)
                # Draw joints
                for px, py in landmark_pixel_coords:
                    cv2.circle(img, (px, py), 4, (0, 255, 128), -1)
                    cv2.circle(img, (px, py), 5, (0, 100, 50), 1)
        else:
            frame_features = np.zeros(NUM_COORDS, dtype=np.float32)

        self.buffer.append(frame_features)
        self.hand_present_history.append(has_hand)

        # Run inference every 2 frames when buffer is full
        if len(self.buffer) == BUFFER_SIZE and (self.frame_count % 2 == 0):
            # Verify that at least 5 frames had a hand to avoid ghost detections
            hand_frame_count = sum(self.hand_present_history)
            if hand_frame_count >= 5:
                input_seq = np.expand_dims(np.array(self.buffer), axis=0)
                try:
                    preds = self.model.predict(input_seq, verbose=0)[0]
                    pred_idx = int(np.argmax(preds))
                    confidence = float(preds[pred_idx])
                    gesture_name = self.mapping.get(str(pred_idx), "Unknown")

                    with self.lock:
                        self.latest_gesture = gesture_name
                        self.latest_confidence = confidence
                        self.hand_detected = True

                        now = time.time()
                        # Execute Action if criteria met
                        if (
                            self.actions_enabled
                            and gesture_name in GESTURE_ACTION_MAP
                            and gesture_name != "Doing other things"
                            and confidence >= self.confidence_threshold
                            and (now - self.last_action_time >= self.cooldown_seconds)
                        ):
                            action_info = GESTURE_ACTION_MAP[gesture_name]
                            action_fn = action_info["action"]
                            if action_fn:
                                try:
                                    action_fn()
                                    self.latest_action = f"{action_info['icon']} {action_info['description']}"
                                    self.last_action_time = now
                                    self.action_history.append({
                                        "time": time.strftime("%H:%M:%S"),
                                        "gesture": gesture_name,
                                        "action": action_info["description"],
                                        "confidence": f"{confidence:.1%}"
                                    })
                                    if len(self.action_history) > 10:
                                        self.action_history.pop(0)
                                except Exception as act_err:
                                    self.latest_action = f"Error: {act_err}"
                except Exception:
                    pass
            else:
                with self.lock:
                    self.hand_detected = False
                    self.latest_gesture = "No Hand Detected"
                    self.latest_confidence = 0.0

        # Draw HUD overlay on camera image
        if self.draw_overlay:
            self._draw_hud(img, w, h)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def _draw_hud(self, img, w, h):
        """Draw HUD banner and status indicators directly on frame."""
        # Top translucent bar
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, 65), (20, 20, 25), -1)
        cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

        with self.lock:
            gesture = self.latest_gesture
            conf = self.latest_confidence
            action = self.latest_action
            now = time.time()
            elapsed_since_act = now - self.last_action_time
            buf_len = len(self.buffer)
            active = self.actions_enabled

        # Gesture & Confidence Text
        if gesture not in ["Waiting for input...", "No Hand Detected"]:
            color = (0, 255, 100) if conf >= self.confidence_threshold else (0, 180, 255)
            text = f"{gesture} ({conf:.0%})"
        else:
            color = (180, 180, 180)
            text = gesture

        cv2.putText(img, text, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)

        # Buffer status
        buf_text = f"Buffer: {buf_len}/{BUFFER_SIZE}"
        cv2.putText(img, buf_text, (w - 180, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

        # Action status or controls badge
        if active:
            if elapsed_since_act < 1.2 and action != "None":
                act_text = f"Triggered: {action}"
                cv2.putText(img, act_text, (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 240, 255), 1, cv2.LINE_AA)
            else:
                cv2.putText(img, "PyAutoGUI Controls: ACTIVE", (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 220, 120), 1, cv2.LINE_AA)
        else:
            cv2.putText(img, "PyAutoGUI Controls: PAUSED", (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 150, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------
# Streamlit Application UI
# ---------------------------------------------------------
def main():
    st.set_page_config(
        page_title="Gesture Control System",
        page_icon="✋",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Custom Header Style
    st.markdown(
        """
        <style>
        .main-header {
            font-size: 2.2rem;
            font-weight: 700;
            color: #4CAF50;
            margin-bottom: 0px;
        }
        .sub-header {
            font-size: 1.05rem;
            color: #888888;
            margin-bottom: 20px;
        }
        .metric-card {
            background-color: #1e1e24;
            padding: 15px;
            border-radius: 10px;
            border-left: 5px solid #4CAF50;
            margin-bottom: 12px;
        }
        .gesture-name {
            font-size: 1.4rem;
            font-weight: 600;
            color: #FFFFFF;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.markdown('<p class="main-header">✋ Real-Time Gesture Control System</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Control your PC hands-free using MediaPipe Hand Tracking & LSTM Gesture Recognition</p>', unsafe_allow_html=True)

    # Verify model and labels
    try:
        model, model_file = load_gesture_model()
        labels = load_label_mapping()
        detector = init_hand_landmarker()
    except Exception as e:
        st.error(f"Initialization error: {e}")
        st.stop()

    # Sidebar: Settings & Legend
    with st.sidebar:
        st.header("⚙️ Settings & Controls")

        actions_enabled = st.checkbox(
            "Enable PyAutoGUI Actions",
            value=True,
            help="When checked, gestures will trigger real keyboard and mouse actions."
        )

        draw_overlay = st.checkbox(
            "Show Hand Landmarks & HUD",
            value=True,
            help="Render real-time hand skeleton and gesture labels onto the video stream."
        )

        st.subheader("🎯 Tuning")
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.50,
            max_value=0.95,
            value=0.70,
            step=0.05,
            help="Minimum model confidence required to execute an action."
        )

        cooldown_sec = st.slider(
            "Action Cooldown (sec)",
            min_value=0.5,
            max_value=3.0,
            value=1.5,
            step=0.25,
            help="Time window between consecutive triggered actions to prevent multi-firing."
        )

        st.divider()

        st.subheader("🤖 Model Info")
        st.caption(f"**Model File:** `{model_file}`")
        st.caption(f"**Architecture:** 2-layer LSTM + Dense (Keras 2 / TF 2.13)")
        st.caption(f"**Input Shape:** `(37 frames, 63 landmarks)`")
        st.caption(f"**Landmarker:** `hand_landmarker.task` (MediaPipe Tasks)")

        st.divider()

        st.subheader("📋 Gesture Mappings")
        for g_name, info in GESTURE_ACTION_MAP.items():
            if info["action"] is not None:
                st.markdown(f"**{info['icon']} {g_name}** → `{info['description']}`")
            else:
                st.markdown(f"**{info['icon']} {g_name}** → *(No Action / Idle)*")

    # Main Body Layout: 2 Columns
    col_video, col_info = st.columns([1.6, 1.0], gap="medium")

    with col_video:
        st.subheader("📹 Live Video Stream")
        st.caption("Click **START** below to turn on the camera. Move your hand into view to control your computer.")

        rtc_config = RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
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
                threshold=conf_threshold,
                cooldown=cooldown_sec,
                enabled=actions_enabled,
                overlay=draw_overlay
            )

    with col_info:
        st.subheader("📊 Recognition Status")

        # Telemetry Display
        gesture_placeholder = st.empty()
        confidence_placeholder = st.empty()
        action_placeholder = st.empty()
        history_placeholder = st.empty()

        # Update telemetry from processor if running
        if webrtc_ctx.video_processor:
            proc = webrtc_ctx.video_processor
            with proc.lock:
                cur_gesture = proc.latest_gesture
                cur_conf = proc.latest_confidence
                cur_action = proc.latest_action
                history = list(proc.action_history)

            icon = GESTURE_ACTION_MAP.get(cur_gesture, {}).get("icon", "✋")
            gesture_placeholder.markdown(
                f"""
                <div class="metric-card">
                    <div style="color: #AAAAAA; font-size: 0.85rem;">RECOGNIZED GESTURE</div>
                    <div class="gesture-name">{icon} {cur_gesture}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

            confidence_placeholder.progress(min(max(cur_conf, 0.0), 1.0), text=f"Confidence: {cur_conf:.1%}")

            action_placeholder.markdown(
                f"""
                <div class="metric-card" style="border-left-color: #2196F3;">
                    <div style="color: #AAAAAA; font-size: 0.85rem;">LAST TRIGGERED ACTION</div>
                    <div class="gesture-name" style="color: #64B5F6;">{cur_action}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

            if history:
                history_placeholder.markdown("### 🕒 Recent Action Log")
                history_data = []
                for item in reversed(history[-5:]):
                    history_data.append(f"- **{item['time']}**: `{item['gesture']}` ({item['confidence']}) → **{item['action']}**")
                history_placeholder.markdown("\n".join(history_data))
        else:
            gesture_placeholder.info("Camera is offline. Click **START** on the video feed to begin recognition.")
            confidence_placeholder.progress(0, text="Confidence: 0.0%")
            action_placeholder.markdown(
                """
                <div class="metric-card" style="border-left-color: #777;">
                    <div style="color: #AAAAAA; font-size: 0.85rem;">LAST TRIGGERED ACTION</div>
                    <div class="gesture-name" style="color: #AAA;">Awaiting Stream</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with st.expander("💡 Pro Tips & Usage Guide", expanded=False):
            st.markdown(
                """
                1. **Lighting & Contrast:** Ensure your hand is well-lit and contrasts with your background.
                2. **Gesture Timing:** Hold or perform gestures smoothly across ~1 to 1.5 seconds so the 37-frame buffer captures the full motion.
                3. **Safety Fail-safe:** If PyAutoGUI does unexpected mouse movements, move your physical mouse cursor into any corner of your screen to trigger the fail-safe abort.
                4. **Testing Safely:** You can uncheck *'Enable PyAutoGUI Actions'* in the sidebar to test gesture recognition without firing keystrokes!
                """
            )

if __name__ == "__main__":
    main()

