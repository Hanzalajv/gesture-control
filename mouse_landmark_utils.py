import json
import os
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# ---------------------------------------------------------------------------
# Exact 7 Mode 2 Gestures Metadata & Specifications
# ---------------------------------------------------------------------------
GESTURE_CLASSES = [
    {
        "id": 0,
        "name": "Move Mouse",
        "desc": "Index finger UP only (middle, ring, pinky curled, thumb relaxed)",
        "tip": "Slowly move hand around the frame & tilt slightly",
        "color": (0, 255, 100),       # BGR: Bright Green
    },
    {
        "id": 1,
        "name": "Stop Mouse",
        "desc": "Open Palm (all 4 fingers UP & relaxed)",
        "tip": "Hold open palm, shift slightly left/right/closer/farther",
        "color": (0, 165, 255),       # BGR: Orange
    },
    {
        "id": 2,
        "name": "Left Click",
        "desc": "Pinch Index + Thumb tips firmly together",
        "tip": "Keep pinched, shift hand slightly around frame",
        "color": (0, 240, 255),       # BGR: Yellow
    },
    {
        "id": 3,
        "name": "Right Click",
        "desc": "Pinch Middle + Thumb tips firmly together",
        "tip": "Keep pinched, shift hand slightly around frame",
        "color": (255, 100, 255),     # BGR: Magenta / Pink
    },
    {
        "id": 4,
        "name": "Scroll",
        "desc": "Two fingers UP (Index + Middle together, ring & pinky curled)",
        "tip": "Move hand gently up and down while holding pose",
        "color": (100, 200, 255),     # BGR: Light Blue
    },
    {
        "id": 5,
        "name": "Volume Up",
        "desc": "Strict Thumbs UP (all 4 fingers curled into fist, thumb pointing UP)",
        "tip": "Rotate wrist slightly and vary distance",
        "color": (0, 230, 255),       # BGR: Gold / Cyan
    },
    {
        "id": 6,
        "name": "Volume Down",
        "desc": "Strict Thumbs DOWN (all 4 fingers curled into fist, thumb pointing DOWN)",
        "tip": "Rotate wrist slightly and vary distance",
        "color": (0, 140, 255),       # BGR: Dark Orange
    },
]

IDX_TO_LABEL: Dict[int, str] = {g["id"]: g["name"] for g in GESTURE_CLASSES}
LABEL_TO_IDX: Dict[str, int] = {g["name"]: g["id"] for g in GESTURE_CLASSES}
NUM_CLASSES: int = len(GESTURE_CLASSES)  # Exactly 7

# Standard 21-Landmark Skeleton Topology
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index finger
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle finger
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),                               # Palm base
]


# ---------------------------------------------------------------------------
# Shared Landmark Normalization (100% Consistent Across Recording & Training)
# ---------------------------------------------------------------------------
def normalize_landmarks(landmarks: Union[List, np.ndarray]) -> np.ndarray:
    """
    Normalize 21 3D hand landmarks:
    1. Extract 21 (x, y, z) coordinates.
    2. Center at wrist (Landmark 0): coords = coords - coords[0]
    3. Normalize by palm_size = np.linalg.norm(coords[9]) (Wrist 0 to Middle MCP 9).
       If palm_size > 1e-6: coords = coords / palm_size.
       (Using palm_size instead of max-norm keeps scale invariant even when
        curling fingers into a fist for Volume Up/Down).
    4. Flatten to a float32 vector of shape (63,).
    """
    if hasattr(landmarks[0], "x"):
        coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    else:
        coords = np.array(landmarks, dtype=np.float32).reshape(21, 3)

    # 1. Center coordinates at wrist (Landmark 0)
    coords -= coords[0]

    # 2. Scale by Euclidean distance from Wrist (0) to Middle MCP (9)
    palm_size = float(np.linalg.norm(coords[9]))
    if palm_size > 1e-6:
        coords /= palm_size

    return coords.flatten().astype(np.float32)


# ---------------------------------------------------------------------------
# MediaPipe Hand Landmarker Initializer (Tasks API)
# ---------------------------------------------------------------------------
def create_hand_landmarker(model_path: str = "hand_landmarker.task", num_hands: int = 1):
    """
    Initializes MediaPipe HandLandmarker using the Tasks API with hand_landmarker.task.
    Pre-warms the detector with a blank frame to ensure zero initial inference latency.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"MediaPipe task model '{model_path}' not found in current directory ({os.getcwd()})!"
        )

    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    base = python.BaseOptions(model_asset_path=model_path)
    opts = vision.HandLandmarkerOptions(
        base_options=base,
        num_hands=num_hands,
        running_mode=vision.RunningMode.IMAGE,
    )
    detector = vision.HandLandmarker.create_from_options(opts)

    # Warm up detector
    dummy_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    dummy_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=dummy_bgr)
    _ = detector.detect(dummy_mp)

    return detector


# ---------------------------------------------------------------------------
# Visualization & Skeleton Overlay Helper
# ---------------------------------------------------------------------------
def draw_hand_skeleton(
    img: np.ndarray,
    landmarks,
    color_bones: Tuple[int, int, int] = (0, 220, 255),
    color_joints: Tuple[int, int, int] = (0, 255, 128),
) -> None:
    """Draw hand skeleton connections and joints on an OpenCV BGR image."""
    h, w = img.shape[:2]
    pts = []
    if hasattr(landmarks[0], "x"):
        for lm in landmarks:
            pts.append((int(lm.x * w), int(lm.y * h)))
    else:
        coords = np.array(landmarks).reshape(-1, 3 if len(landmarks) == 63 else 2)
        for c in coords:
            pts.append((int(c[0] * w), int(c[1] * h)))

    if len(pts) >= 21:
        for p1, p2 in HAND_CONNECTIONS:
            if p1 < len(pts) and p2 < len(pts):
                cv2.line(img, pts[p1], pts[p2], color_bones, 2, cv2.LINE_AA)
        for px, py in pts:
            cv2.circle(img, (px, py), 4, color_joints, -1, cv2.LINE_AA)
            cv2.circle(img, (px, py), 5, (0, 100, 50), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Mode 2 MLP Model Architecture & Weight Serializers (TF 2.13 Compatible)
# ---------------------------------------------------------------------------
def build_mouse_mlp(num_classes: int = NUM_CLASSES) -> models.Sequential:
    """
    Constructs the 63-feature MLP classifier:
    Input(63) -> Dense(128, relu) -> BatchNormalization -> Dropout(0.3)
              -> Dense(64, relu)  -> BatchNormalization -> Dropout(0.3)
              -> Dense(32, relu)  -> Dense(num_classes, softmax)
    """
    model = models.Sequential([
        layers.Input(shape=(63,)),
        layers.Dense(128, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    return model


def save_mouse_model_weights_npz(model: tf.keras.Model, filepath: str = "mouse_model_custom_weights.npz") -> None:
    """
    Saves model weights as raw NumPy arrays inside an .npz archive.
    This guarantees zero serialization/deserialization issues across TF/Keras versions.
    """
    weights = model.get_weights()
    np.savez_compressed(filepath, **{f"arr_{i}": w for i, w in enumerate(weights)})


def load_mouse_model_from_weights_npz(
    filepath: str = "mouse_model_custom_weights.npz",
    num_classes: int = NUM_CLASSES,
) -> models.Sequential:
    """Builds the MLP architecture and loads weights from a raw NumPy .npz file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model weights file '{filepath}' does not exist!")

    model = build_mouse_mlp(num_classes=num_classes)
    data = np.load(filepath)
    model.set_weights([data[f"arr_{i}"] for i in range(len(data.files))])
    return model


def save_label_mapping(filepath: str = "mouse_label_mapping_custom.json") -> None:
    """Exports custom 7-class label mapping to JSON format matching app.py expectations."""
    mapping_payload = {
        "idx_to_label": {str(k): v for k, v in IDX_TO_LABEL.items()},
        "label_to_idx": LABEL_TO_IDX,
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(mapping_payload, f, indent=2)
