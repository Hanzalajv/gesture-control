import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pyautogui

# Set PyAutoGUI safety parameters
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.0

from mouse_landmark_utils import (
    GESTURE_CLASSES,
    IDX_TO_LABEL,
    LABEL_TO_IDX,
    NUM_CLASSES,
    create_hand_landmarker,
    draw_hand_skeleton,
    load_mouse_model_from_weights_npz,
    normalize_landmarks,
)


def draw_probability_bars(
    img: np.ndarray,
    probs: np.ndarray,
    pred_idx: int,
    start_x: int = 15,
    start_y: int = 120,
    bar_width: int = 170,
    bar_height: int = 14,
    spacing: int = 24,
) -> None:
    """Renders a clean live probability HUD for all 7 gesture classes."""
    h, w = img.shape[:2]
    # Semi-transparent background card for the probabilities
    card_w = bar_width + 155
    card_h = (len(GESTURE_CLASSES) * spacing) + 38
    card_overlay = img.copy()
    cv2.rectangle(card_overlay, (start_x - 10, start_y - 25), (start_x + card_w, start_y + card_h - 15), (20, 20, 26), -1)
    cv2.addWeighted(card_overlay, 0.78, img, 0.22, 0, img)

    # Title
    cv2.putText(
        img, "LIVE ML PROBABILITIES", (start_x, start_y - 8),
        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 230, 255), 1, cv2.LINE_AA
    )

    for i, g in enumerate(GESTURE_CLASSES):
        gid = g["id"]
        p = float(probs[gid]) if probs is not None and gid < len(probs) else 0.0
        y = start_y + (i * spacing) + 14

        # Text label
        is_winner = (gid == pred_idx and p >= 0.40)
        label_color = (0, 255, 100) if is_winner else (180, 180, 180)
        font_weight = 2 if is_winner else 1
        name_str = f"{g['name'][:12]:<12}"
        cv2.putText(img, name_str, (start_x, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, label_color, font_weight, cv2.LINE_AA)

        # Bar background
        bx = start_x + 95
        cv2.rectangle(img, (bx, y), (bx + bar_width, y + bar_height), (50, 50, 60), -1)

        # Filled bar
        fill_w = int(bar_width * np.clip(p, 0.0, 1.0))
        bar_color = g["color"] if is_winner else (100, 150, 180)
        if fill_w > 0:
            cv2.rectangle(img, (bx, y), (bx + fill_w, y + bar_height), bar_color, -1)

        # Percentage text
        pct_str = f"{p * 100:4.1f}%"
        cv2.putText(img, pct_str, (bx + bar_width + 8, y + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.38, label_color, 1, cv2.LINE_AA)


def main():
    print("\n" + "=" * 70)
    print("   🚀 Mode 2 Custom Trained Model — Real-Time Live Webcam Tester")
    print("=" * 70)

    weights_path = "mouse_model_custom_weights.npz"
    if not os.path.exists(weights_path):
        print(f"❌ Error: Model weights '{weights_path}' not found!")
        print("   Please run 'train_mouse_mlp.py' first.")
        return

    # 1. Load Custom Trained MLP
    print(f"📦 Loading custom MLP model from: {weights_path}...")
    model = load_mouse_model_from_weights_npz(weights_path, num_classes=NUM_CLASSES)
    # Warm up model
    dummy = np.zeros((1, 63), dtype=np.float32)
    _ = model.predict(dummy, verbose=0)
    print("✅ Model loaded and warmed up successfully!")

    # 2. Initialize MediaPipe Detector
    print("⚡ Initializing MediaPipe HandLandmarker (Tasks API)...")
    try:
        detector = create_hand_landmarker("hand_landmarker.task")
        import mediapipe as mp
    except Exception as e:
        print(f"❌ Error initializing MediaPipe: {e}")
        return

    # 3. Open Webcam
    print("📹 Connecting to webcam index 0...")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Could not open webcam index 0. Check permissions or close other apps.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    cv2.namedWindow("Mode 2 Custom Model Tester", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Mode 2 Custom Model Tester", 1100, 620)

    actions_enabled = False  # Press 'A' to toggle real OS mouse actions
    prev_time = time.monotonic()
    fps = 0.0

    # Relative mouse tracking state
    prev_index_pos: Optional[Tuple[float, float]] = None
    smooth_dx = 0.0
    smooth_dy = 0.0
    screen_w, screen_h = pyautogui.size()
    cursor_x = float(screen_w // 2)
    cursor_y = float(screen_h // 2)

    # Click debounce state
    last_click_time = 0.0
    left_click_held = False
    right_click_held = False

    print("\n✅ Live test running! Watch the OpenCV window.")
    print("Shortcuts:")
    print("  [A] Toggle Real Desktop Actions (Cursor Move, Click, Scroll, Volume)")
    print("  [Q] or [ESC] Quit\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            # Natural Mirror view (x-flip)
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            now = time.monotonic()

            # Compute FPS
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 0.85 * fps + 0.15 * (1.0 / dt)

            # MediaPipe Landmark Detection
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            detection_result = detector.detect(mp_image)

            has_hand = False
            raw_landmarks = None
            pred_idx = -1
            pred_name = "No Hand Detected"
            pred_conf = 0.0
            probs = np.zeros(NUM_CLASSES, dtype=np.float32)

            if detection_result and detection_result.hand_landmarks:
                has_hand = True
                raw_landmarks = detection_result.hand_landmarks[0]
                draw_hand_skeleton(frame, raw_landmarks)

                # Normalized 63-D feature extraction
                norm_vec = normalize_landmarks(raw_landmarks)

                # Model Prediction
                preds = model.predict(norm_vec[np.newaxis, :], verbose=0)[0]
                probs = preds
                pred_idx = int(np.argmax(preds))
                pred_conf = float(preds[pred_idx])
                pred_name = IDX_TO_LABEL.get(pred_idx, "Unknown")

                # =========================================================
                # Real-Time Mouse Action Execution (When Actions are Enabled)
                # =========================================================
                if actions_enabled:
                    lm8 = raw_landmarks[8]  # Index tip
                    norm_x, norm_y = lm8.x, lm8.y

                    if pred_name == "Move Mouse" and pred_conf >= 0.50:
                        if prev_index_pos is None:
                            # Clutch Anchor frame: zero movement
                            curr_pos = pyautogui.position()
                            cursor_x, cursor_y = float(curr_pos[0]), float(curr_pos[1])
                            prev_index_pos = (norm_x, norm_y)
                            smooth_dx, smooth_dy = 0.0, 0.0
                        else:
                            raw_dx = norm_x - prev_index_pos[0]
                            raw_dy = norm_y - prev_index_pos[1]
                            prev_index_pos = (norm_x, norm_y)

                            if (raw_dx**2 + raw_dy**2)**0.5 >= 0.0025:
                                smooth_dx = 0.35 * raw_dx + 0.65 * smooth_dx
                                smooth_dy = 0.35 * raw_dy + 0.65 * smooth_dy
                                speed = (smooth_dx**2 + smooth_dy**2)**0.5
                                accel = 1.0 + min(speed * 18.0, 1.5)

                                cursor_x += smooth_dx * screen_w * 1.8 * accel
                                cursor_y += smooth_dy * screen_h * 1.8 * accel
                                cursor_x = float(np.clip(cursor_x, 2, screen_w - 3))
                                cursor_y = float(np.clip(cursor_y, 2, screen_h - 3))
                                pyautogui.moveTo(int(cursor_x), int(cursor_y), _pause=False)
                    else:
                        # Reset clutch anchor when paused
                        prev_index_pos = None
                        smooth_dx, smooth_dy = 0.0, 0.0

                    # Clicks with hysteresis debounce
                    if pred_name == "Left Click" and pred_conf >= 0.65:
                        if not left_click_held and (now - last_click_time) > 0.35:
                            pyautogui.click(button="left")
                            left_click_held = True
                            last_click_time = now
                    else:
                        left_click_held = False

                    if pred_name == "Right Click" and pred_conf >= 0.65:
                        if not right_click_held and (now - last_click_time) > 0.45:
                            pyautogui.click(button="right")
                            right_click_held = True
                            last_click_time = now
                    else:
                        right_click_held = False

                    # Scroll
                    if pred_name == "Scroll" and pred_conf >= 0.60:
                        # Smooth slow scroll up/down
                        pyautogui.scroll(60)

                    # Volume
                    if (now - last_click_time) > 0.30:
                        if pred_name == "Volume Up" and pred_conf >= 0.70:
                            pyautogui.press("volumeup")
                            last_click_time = now
                        elif pred_name == "Volume Down" and pred_conf >= 0.70:
                            pyautogui.press("volumedown")
                            last_click_time = now
            else:
                prev_index_pos = None

            # -------------------------------------------------------------
            # Top HUD Banner (Gesture Display & Status)
            # -------------------------------------------------------------
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 85), (15, 15, 20), -1)
            cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

            # Action status badge
            act_text = "OS ACTIONS: ON" if actions_enabled else "OS ACTIONS: OFF [Press 'A' to enable]"
            act_color = (0, 255, 100) if actions_enabled else (0, 160, 255)
            cv2.putText(frame, act_text, (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, act_color, 1, cv2.LINE_AA)

            # Active Gesture Pill
            if has_hand and pred_conf >= 0.40:
                g_meta = GESTURE_CLASSES[pred_idx]
                pill_color = g_meta["color"]
                pill_text = f"🎯 {pred_name.upper()} ({pred_conf*100:.1f}%)"
            elif has_hand:
                pill_color = (150, 150, 150)
                pill_text = f"UNCERTAIN ({pred_name}: {pred_conf*100:.1f}%)"
            else:
                pill_color = (100, 100, 100)
                pill_text = "👋 WAITING FOR HAND"

            cv2.putText(frame, pill_text, (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.90, pill_color, 2, cv2.LINE_AA)

            # FPS Counter in Upper Right
            cv2.putText(
                frame, f"FPS: {fps:.1f}", (w - 120, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1, cv2.LINE_AA
            )

            # -------------------------------------------------------------
            # Left Probability Bars
            # -------------------------------------------------------------
            draw_probability_bars(frame, probs, pred_idx, start_x=20, start_y=120)

            # Show Frame
            cv2.imshow("Mode 2 Custom Model Tester", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                print("\nExiting tester...")
                break
            elif key in (ord("a"), ord("A")):
                actions_enabled = not actions_enabled
                state_str = "ENABLED (Gestures will control your mouse!)" if actions_enabled else "MUTED"
                print(f"👉 OS Actions {state_str}")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("✅ Tester closed cleanly.")


if __name__ == "__main__":
    main()
