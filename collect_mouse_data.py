import os
import re
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Audio feedback helper (Windows winsound with non-blocking threads and safe fallback)
def play_sound(freq: int, duration: int) -> None:
    def _beep():
        try:
            import winsound
            winsound.Beep(freq, duration)
        except Exception:
            pass
    threading.Thread(target=_beep, daemon=True).start()


from mouse_landmark_utils import (
    GESTURE_CLASSES,
    HAND_CONNECTIONS,
    IDX_TO_LABEL,
    LABEL_TO_IDX,
    NUM_CLASSES,
    create_hand_landmarker,
    draw_hand_skeleton,
    normalize_landmarks,
)


# ---------------------------------------------------------------------------
# UI Drawing Utilities
# ---------------------------------------------------------------------------
def draw_text_with_shadow(
    img: np.ndarray,
    text: str,
    org: Tuple[int, int],
    font_face: int,
    font_scale: float,
    color: Tuple[int, int, int],
    thickness: int = 1,
    shadow_color: Tuple[int, int, int] = (0, 0, 0),
    shadow_offset: int = 2,
) -> None:
    """Draws clean anti-aliased text with a contrasting drop shadow."""
    sx, sy = org[0] + shadow_offset, org[1] + shadow_offset
    cv2.putText(img, text, (sx, sy), font_face, font_scale, shadow_color, thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, org, font_face, font_scale, color, thickness, cv2.LINE_AA)


def draw_hud(
    img: np.ndarray,
    gesture_info: Dict,
    current_index: int,
    total_gestures: int,
    state: str,
    sample_count: int,
    target_samples: int,
    countdown_value: int,
    hand_detected: bool,
    blink_state: bool,
    username: str,
) -> None:
    """Renders informative HUD overlays, instructions, and progress bars."""
    h, w = img.shape[:2]
    overlay = img.copy()

    # 1. Top HUD Banner (semi-transparent dark background)
    cv2.rectangle(overlay, (0, 0), (w, 110), (18, 18, 22), -1)

    # 2. Bottom HUD Banner
    cv2.rectangle(overlay, (0, h - 75), (w, h), (18, 18, 22), -1)

    # Blend top and bottom overlay banners
    cv2.addWeighted(overlay, 0.82, img, 0.18, 0, img)

    # 3. Top Banner Header
    g_id = gesture_info["id"]
    g_name = gesture_info["name"]
    g_desc = gesture_info["desc"]
    g_tip = gesture_info["tip"]
    g_color = gesture_info.get("color", (0, 240, 255))

    header_text = f"GESTURE [{current_index + 1}/{total_gestures}]: {g_name.upper()} (ID: {g_id})"
    draw_text_with_shadow(img, header_text, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, g_color, 2)

    # Sub-text: Pose Description & Tip
    draw_text_with_shadow(img, f"Pose: {g_desc}", (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1)
    draw_text_with_shadow(img, f"Tip:  {g_tip}", (20, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 220, 255), 1)

    # User & Dataset Tag in Upper Right
    draw_text_with_shadow(
        img, f"Recorder: @{username}", (w - 230, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 180), 1
    )

    # 4. State-Specific Overlays
    if state == "WAITING":
        # Centered instruction banner
        banner_y = h // 2 - 20
        cv2.rectangle(img, (w // 2 - 320, banner_y - 35), (w // 2 + 320, banner_y + 35), (35, 35, 45), -1)
        cv2.rectangle(img, (w // 2 - 320, banner_y - 35), (w // 2 + 320, banner_y + 35), g_color, 2)
        draw_text_with_shadow(
            img, "READY TO RECORD", (w // 2 - 130, banner_y - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2
        )
        draw_text_with_shadow(
            img, "Position your hand & press [SPACE] to start", (w // 2 - 250, banner_y + 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 240, 255), 1
        )

        # Bottom Prompt
        prompt = "[SPACE] Start Countdown   |   [S] Skip Gesture   |   [Q] Save & Quit"
        draw_text_with_shadow(img, prompt, (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    elif state == "COUNTDOWN":
        # Large yellow countdown box
        box_w, box_h = 360, 160
        bx, by = (w - box_w) // 2, (h - box_h) // 2
        cv2.rectangle(img, (bx, by), (bx + box_w, by + box_h), (20, 20, 30), -1)
        cv2.rectangle(img, (bx, by), (bx + box_w, by + box_h), (0, 220, 255), 3)

        draw_text_with_shadow(
            img, f"GET READY: \"{g_name}\"", (bx + 25, by + 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2
        )
        cd_str = str(countdown_value)
        draw_text_with_shadow(
            img, cd_str, (bx + box_w // 2 - 25, by + 125),
            cv2.FONT_HERSHEY_SIMPLEX, 2.6, (0, 255, 255), 5
        )

        prompt = "Hold the requested pose steady in front of the camera..."
        draw_text_with_shadow(img, prompt, (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1)

    elif state == "RECORDING":
        # 1. Bright Red Border around frame
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)

        # 2. Blinking REC Indicator
        if blink_state:
            cv2.circle(img, (w - 110, 75), 9, (0, 0, 255), -1)
            draw_text_with_shadow(img, "REC", (w - 92, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 0, 255), 2)
        else:
            draw_text_with_shadow(img, "REC", (w - 92, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (100, 100, 150), 2)

        # 3. Hand-Detection Guard Warning
        if not hand_detected:
            warn_w, warn_h = 480, 50
            wx, wy = (w - warn_w) // 2, h // 2 - 25
            cv2.rectangle(img, (wx, wy), (wx + warn_w, wy + warn_h), (0, 100, 255), -1)
            cv2.rectangle(img, (wx, wy), (wx + warn_w, wy + warn_h), (0, 220, 255), 2)
            draw_text_with_shadow(
                img, "⚠️ NO HAND DETECTED - Recording Paused", (wx + 15, wy + 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2
            )

        # 4. Live Progress Bar
        pct = min(1.0, sample_count / max(1, target_samples))
        bar_w = w - 40
        bar_x = 20
        bar_y = h - 50
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + 14), (60, 60, 70), -1)
        fill_w = int(bar_w * pct)
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + fill_w, bar_y + 14), (0, 230, 255), -1)

        # Progress text
        samples_remaining = max(0, target_samples - sample_count)
        est_seconds_left = samples_remaining / 28.0
        prog_text = (
            f"Recorded: {sample_count}/{target_samples} samples ({int(pct * 100)}%)  |  "
            f"~{est_seconds_left:.1f}s remaining  |  Vary hand position & tilt slightly"
        )
        draw_text_with_shadow(img, prog_text, (20, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

    elif state == "DONE":
        # Green completion banner
        banner_w, banner_h = 560, 100
        bx, by = (w - banner_w) // 2, (h - banner_h) // 2
        cv2.rectangle(img, (bx, by), (bx + banner_w, by + banner_h), (25, 45, 25), -1)
        cv2.rectangle(img, (bx, by), (bx + banner_w, by + banner_h), (0, 255, 100), 3)

        draw_text_with_shadow(
            img, f"SUCCESS! Saved {sample_count} Samples", (bx + 60, by + 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 255, 100), 2
        )
        draw_text_with_shadow(
            img, f"Class: \"{g_name}\" captured cleanly", (bx + 115, by + 75),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 255, 230), 1
        )

        prompt = "[SPACE] Next Gesture   |   [R] Redo This Gesture   |   [Q] Save & Quit"
        draw_text_with_shadow(img, prompt, (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 100), 1)


# ---------------------------------------------------------------------------
# Main Interactive Guided Recording Application
# ---------------------------------------------------------------------------
def run_collector():
    print("\n" + "=" * 70)
    print("   🎮 Mode 2 Interactive Gesture Data Collector (MediaPipe 3D)")
    print("=" * 70)
    print("This tool guides you through recording the exact 7 Mode 2 gestures:")
    for g in GESTURE_CLASSES:
        print(f"  [{g['id']}] {g['name']:15s} - {g['desc']}")
    print("-" * 70)

    # 1. User & Output Configuration
    raw_name = input("\nEnter your name or ID (e.g., hanzala, member2) [default: user]: ").strip()
    if not raw_name:
        raw_name = "user"
    username = re.sub(r"[^a-zA-Z0-9_\-]", "_", raw_name.lower())

    samples_input = input("Enter samples per gesture [default: 250 (~9 seconds)]: ").strip()
    try:
        target_samples = int(samples_input) if samples_input else 250
    except ValueError:
        target_samples = 250

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "custom_mouse_data")
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, f"{username}_data.npz")

    # Check for existing user file
    existing_X: List[np.ndarray] = []
    existing_y: List[int] = []
    if os.path.exists(out_file):
        print(f"\n⚠️  Found existing data file for '{username}': {out_file}")
        action = input("Choose: [A]ppend to existing data / [O]verwrite / [N]ew name? [A]: ").strip().lower()
        if action == "o":
            print(f"Overwriting {out_file} when session completes.")
        elif action == "n":
            raw_name = input("Enter new name: ").strip() or "user_new"
            username = re.sub(r"[^a-zA-Z0-9_\-]", "_", raw_name.lower())
            out_file = os.path.join(out_dir, f"{username}_data.npz")
        else:
            try:
                data = np.load(out_file)
                existing_X = list(data["X"])
                existing_y = list(data["y"])
                print(f"Loaded {len(existing_X)} existing samples from {out_file}.")
            except Exception as e:
                print(f"Could not read existing file: {e}. Starting fresh.")

    # 2. Initialize MediaPipe Detector
    print("\n⚡ Initializing MediaPipe HandLandmarker (Tasks API)...")
    try:
        detector = create_hand_landmarker("hand_landmarker.task")
        import mediapipe as mp
    except Exception as e:
        print(f"❌ Error initializing MediaPipe HandLandmarker: {e}")
        return

    # 3. Open Webcam
    print("📹 Connecting to webcam index 0...")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Could not open webcam index 0. Ensure no other application (e.g. browser) is using it.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    cv2.namedWindow("Mode 2 Gesture Data Collector", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Mode 2 Gesture Data Collector", 1024, 576)

    # In-memory storage for this session
    session_X: List[np.ndarray] = []
    session_y: List[int] = []
    class_recorded_counts: Dict[int, int] = {g["id"]: 0 for g in GESTURE_CLASSES}

    gesture_idx = 0
    total_gestures = len(GESTURE_CLASSES)

    # State variables per gesture
    # States: "WAITING", "COUNTDOWN", "RECORDING", "DONE"
    current_state = "WAITING"
    current_gesture_samples: List[np.ndarray] = []

    countdown_start_time = 0.0
    countdown_seconds = 3
    last_sample_time = 0.0
    blink_timer = 0.0
    blink_state = True

    print("\n✅ Webcam active. Follow the on-screen instructions on the OpenCV window.")
    print("Controls: [SPACE] Confirm/Advance  |  [S] Skip  |  [R] Redo  |  [Q] Save & Quit\n")

    try:
        while gesture_idx < total_gestures:
            g_info = GESTURE_CLASSES[gesture_idx]
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            # 1. Flip horizontally BEFORE MediaPipe extraction (Natural Mirror View)
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            now = time.monotonic()

            # Blink timer for REC indicator (~500ms toggle)
            if (now - blink_timer) > 0.45:
                blink_state = not blink_state
                blink_timer = now

            # 2. MediaPipe Landmark Extraction
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            detection_result = detector.detect(mp_image)

            has_hand = False
            raw_landmarks = None
            if detection_result and detection_result.hand_landmarks:
                has_hand = True
                raw_landmarks = detection_result.hand_landmarks[0]
                # Draw live skeleton overlay
                draw_hand_skeleton(frame, raw_landmarks)

            # 3. State Machine Logic
            if current_state == "WAITING":
                # Awaiting user to press SPACE
                pass

            elif current_state == "COUNTDOWN":
                elapsed = now - countdown_start_time
                remaining = countdown_seconds - int(elapsed)
                if remaining <= 0:
                    current_state = "RECORDING"
                    current_gesture_samples = []
                    last_sample_time = now
                    play_sound(1000, 200)  # High pitch: Start recording
                else:
                    countdown_val = remaining

            elif current_state == "RECORDING":
                # Sample rate throttling: ~28-30 samples per second
                if has_hand and (now - last_sample_time) >= (1.0 / 30.0):
                    # Compute normalized 63-D vector
                    norm_vec = normalize_landmarks(raw_landmarks)
                    current_gesture_samples.append(norm_vec)
                    last_sample_time = now

                    # Target reached?
                    if len(current_gesture_samples) >= target_samples:
                        current_state = "DONE"
                        play_sound(1200, 350)  # Completion sound

            elif current_state == "DONE":
                # Awaiting user to press SPACE for next or R for redo
                pass

            # 4. Render HUD & Overlays
            cd_val = max(1, countdown_seconds - int(now - countdown_start_time)) if current_state == "COUNTDOWN" else 0
            draw_hud(
                img=frame,
                gesture_info=g_info,
                current_index=gesture_idx,
                total_gestures=total_gestures,
                state=current_state,
                sample_count=len(current_gesture_samples),
                target_samples=target_samples,
                countdown_value=cd_val,
                hand_detected=has_hand,
                blink_state=blink_state,
                username=username,
            )

            cv2.imshow("Mode 2 Gesture Data Collector", frame)
            key = cv2.waitKey(1) & 0xFF

            # 5. Handle Keyboard Controls
            if key in (ord("q"), ord("Q"), 27):  # Q or ESC: Quit & Save
                print("\n⏹️ Quit requested by user.")
                break

            elif key == ord(" "):  # SPACE key
                if current_state == "WAITING":
                    current_state = "COUNTDOWN"
                    countdown_start_time = time.monotonic()
                    play_sound(750, 150)
                elif current_state == "DONE":
                    # Commit current gesture's samples
                    for s in current_gesture_samples:
                        session_X.append(s)
                        session_y.append(g_info["id"])
                    class_recorded_counts[g_info["id"]] += len(current_gesture_samples)
                    print(f"  [✓] Committed {len(current_gesture_samples)} samples for '{g_info['name']}'.")

                    # Advance to next gesture
                    gesture_idx += 1
                    current_state = "WAITING"
                    current_gesture_samples = []

            elif key in (ord("r"), ord("R")):  # Redo current gesture
                if current_state in ("RECORDING", "DONE"):
                    print(f"  [↺] Resetting recording for '{g_info['name']}'...")
                    current_gesture_samples = []
                    current_state = "WAITING"
                    play_sound(500, 150)

            elif key in (ord("s"), ord("S")):  # Skip current gesture
                if current_state in ("WAITING", "COUNTDOWN"):
                    print(f"  [⏩] Skipped '{g_info['name']}'.")
                    gesture_idx += 1
                    current_state = "WAITING"
                    current_gesture_samples = []

    finally:
        cap.release()
        cv2.destroyAllWindows()

    # 6. Save Dataset & Print Summary
    all_X = existing_X + session_X
    all_y = existing_y + session_y

    if len(all_X) > 0:
        X_arr = np.array(all_X, dtype=np.float32)
        y_arr = np.array(all_y, dtype=np.int32)
        np.savez_compressed(out_file, X=X_arr, y=y_arr)

        print("\n" + "=" * 70)
        print("   🎉 DATA COLLECTION SESSION SUMMARY")
        print("=" * 70)
        print(f"User:           {username}")
        print(f"File Saved:     {out_file}")
        print(f"Session Shapes: X = {X_arr.shape}, y = {y_arr.shape}")
        print("-" * 70)
        print(f"{'Class ID':<10} {'Gesture Name':<20} {'Session':<12} {'Total in File':<15}")
        print("-" * 70)
        for g in GESTURE_CLASSES:
            cid = g["id"]
            sess_cnt = class_recorded_counts.get(cid, 0)
            tot_cnt = int(np.sum(y_arr == cid))
            print(f"[{cid}]        {g['name']:<20} {sess_cnt:<12} {tot_cnt:<15}")
        print("=" * 70)
        print("\nTo train your model, run:")
        print("  .\\venv\\Scripts\\python.exe train_mouse_mlp.py\n")
    else:
        print("\n⚠️ No samples were collected in this session.")


if __name__ == "__main__":
    run_collector()
