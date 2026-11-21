import time
import numpy as np
from virtual_mouse import VirtualMouseEngine, MOUSE_GESTURE_META

class MockLandmark:
    def __init__(self, x, y, z=0.0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

def create_mock_hand(
    wrist_y=0.7,
    index_tip_y=0.3,
    middle_tip_y=0.7,
    ring_tip_y=0.7,
    pinky_tip_y=0.7,
    thumb_tip=(0.4, 0.45),
    index_tip_x=0.5,
    middle_mcp_y=0.5,
):
    """
    Construct a mock 21-landmark hand with defined geometry:
    Landmark indices:
    0: Wrist
    1-4: Thumb (4 is tip)
    5-8: Index (5 MCP, 6 PIP, 7 DIP, 8 TIP)
    9-12: Middle (9 MCP, 10 PIP, 11 DIP, 12 TIP)
    13-16: Ring (13 MCP, 14 PIP, 15 DIP, 16 TIP)
    17-20: Pinky (17 MCP, 18 PIP, 19 DIP, 20 TIP)
    """
    lms = [MockLandmark(0.5, wrist_y) for _ in range(21)]
    # Middle MCP (9) defines palm_size = dist(lm[0], lm[9])
    lms[9] = MockLandmark(0.5, middle_mcp_y)

    # Thumb: 2 (MCP), 3 (IP), 4 (TIP)
    lms[2] = MockLandmark(0.45, 0.55)
    lms[3] = MockLandmark(0.42, 0.50)
    lms[4] = MockLandmark(thumb_tip[0], thumb_tip[1])
    lms[5] = MockLandmark(0.48, 0.52) # Index MCP

    # Index: PIP (6) at 0.50, TIP (8) at index_tip_y
    lms[6] = MockLandmark(index_tip_x, 0.50)
    lms[8] = MockLandmark(index_tip_x, index_tip_y)

    # Middle: PIP (10) at 0.50, TIP (12) at middle_tip_y
    lms[10] = MockLandmark(0.52, 0.50)
    lms[12] = MockLandmark(0.52, middle_tip_y)

    # Ring: PIP (14) at 0.50, TIP (16) at ring_tip_y
    lms[14] = MockLandmark(0.55, 0.50)
    lms[16] = MockLandmark(0.55, ring_tip_y)

    # Pinky: PIP (18) at 0.50, TIP (20) at pinky_tip_y
    lms[18] = MockLandmark(0.58, 0.50)
    lms[20] = MockLandmark(0.58, pinky_tip_y)

    return lms

class MockDetector:
    def __init__(self, hand_landmarks):
        self.hand_landmarks = hand_landmarks

    def detect(self, mp_image):
        class Result:
            pass
        res = Result()
        res.hand_landmarks = [self.hand_landmarks] if self.hand_landmarks else []
        return res

def run_tests():
    print("=== Testing Scale-Invariant Geometric VirtualMouseEngine ===")
    engine = VirtualMouseEngine(actions_enabled=False, alpha=0.35, pinch_threshold=0.28)
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)

    # Test 1: Stop Mouse (Open Palm - all 4 fingers extended: tips at 0.2 < PIP at 0.5)
    palm_hand = create_mock_hand(
        index_tip_y=0.2, middle_tip_y=0.2, ring_tip_y=0.2, pinky_tip_y=0.2,
        thumb_tip=(0.3, 0.3)
    )
    engine.detector = MockDetector(palm_hand)
    _ = engine.process_bgr_frame(dummy_img.copy())
    print(f"1. Open Palm       -> Gesture: {engine.latest_gesture:15s} | Cursor State: {engine.cursor_state}")
    assert engine.latest_gesture == "Stop Mouse", f"Expected Stop Mouse, got {engine.latest_gesture}"
    assert engine.cursor_state == "FROZEN"

    # Test 2: Left Click (Index Up + Thumb Pinching Index: dist(lm8, lm4) is tiny)
    left_click_hand = create_mock_hand(
        index_tip_y=0.25, middle_tip_y=0.6, ring_tip_y=0.6, pinky_tip_y=0.6,
        thumb_tip=(0.50, 0.26) # virtually touching index tip at (0.50, 0.25)
    )
    engine.detector = MockDetector(left_click_hand)
    _ = engine.process_bgr_frame(dummy_img.copy())
    print(f"2. Index-Thumb Pinch-> Gesture: {engine.latest_gesture:15s} | Pinch L: {engine.latest_pinch_left:.2f} | Cursor State: {engine.cursor_state}")
    assert engine.latest_gesture == "Left Click", f"Expected Left Click, got {engine.latest_gesture}"
    assert engine.cursor_state == "FROZEN"

    # Test 3: Right Click (Middle Up + Thumb Pinching Middle: dist(lm12, lm4) is tiny, index curled)
    right_click_hand = create_mock_hand(
        index_tip_y=0.6, middle_tip_y=0.25, ring_tip_y=0.6, pinky_tip_y=0.6,
        thumb_tip=(0.52, 0.26) # virtually touching middle tip at (0.52, 0.25)
    )
    engine.detector = MockDetector(right_click_hand)
    _ = engine.process_bgr_frame(dummy_img.copy())
    print(f"3. Middle-Thumb Pinch-> Gesture: {engine.latest_gesture:15s} | Pinch R: {engine.latest_pinch_right:.2f} | Cursor State: {engine.cursor_state}")
    assert engine.latest_gesture == "Right Click", f"Expected Right Click, got {engine.latest_gesture}"
    assert engine.cursor_state == "FROZEN"

    # Test 4: Scroll (Two Fingers Up: Index & Middle tips at 0.2 < 0.5, Ring & Pinky curled at 0.65)
    scroll_hand_1 = create_mock_hand(
        index_tip_y=0.25, middle_tip_y=0.25, ring_tip_y=0.65, pinky_tip_y=0.65,
        thumb_tip=(0.35, 0.55)
    )
    engine.detector = MockDetector(scroll_hand_1)
    _ = engine.process_bgr_frame(dummy_img.copy())
    print(f"4. Two Fingers Up  -> Gesture: {engine.latest_gesture:15s} | Cursor State: {engine.cursor_state}")
    assert engine.latest_gesture == "Scroll", f"Expected Scroll, got {engine.latest_gesture}"
    assert engine.cursor_state == "FROZEN"

    # Test 5: Volume Up (All 4 fingers curled, thumb pointing up)
    vol_up_hand = create_mock_hand(
        index_tip_y=0.65, middle_tip_y=0.65, ring_tip_y=0.65, pinky_tip_y=0.65,
        thumb_tip=(0.35, 0.25) # lm[4].y (0.25) < lm[3].y (0.50) < lm[2].y (0.55)
    )
    engine.detector = MockDetector(vol_up_hand)
    _ = engine.process_bgr_frame(dummy_img.copy())
    print(f"5. Thumb Up (Fist) -> Gesture: {engine.latest_gesture:15s} | Cursor State: {engine.cursor_state}")
    assert engine.latest_gesture == "Volume Up", f"Expected Volume Up, got {engine.latest_gesture}"
    assert engine.cursor_state == "FROZEN"

    # Test 6: Volume Down (All 4 fingers curled, thumb pointing down)
    vol_down_hand = create_mock_hand(
        index_tip_y=0.65, middle_tip_y=0.65, ring_tip_y=0.65, pinky_tip_y=0.65,
        thumb_tip=(0.35, 0.85) # lm[4].y (0.85) > lm[3].y (0.50) > lm[2].y (0.55)
    )
    # Re-order thumb MCP and IP for downward direction:
    vol_down_hand[2].y = 0.55
    vol_down_hand[3].y = 0.65
    vol_down_hand[4].y = 0.85
    engine.detector = MockDetector(vol_down_hand)
    _ = engine.process_bgr_frame(dummy_img.copy())
    print(f"6. Thumb Down(Fist)-> Gesture: {engine.latest_gesture:15s} | Cursor State: {engine.cursor_state}")
    assert engine.latest_gesture == "Volume Down", f"Expected Volume Down, got {engine.latest_gesture}"
    assert engine.cursor_state == "FROZEN"

    # Test 7: Move Mouse (Index finger up only, thumb separated: pinch_left >= 0.45)
    move_hand = create_mock_hand(
        index_tip_y=0.25, middle_tip_y=0.65, ring_tip_y=0.65, pinky_tip_y=0.65,
        thumb_tip=(0.25, 0.50) # separated from index tip
    )
    engine.detector = MockDetector(move_hand)
    _ = engine.process_bgr_frame(dummy_img.copy())
    print(f"7. Index Up Only   -> Gesture: {engine.latest_gesture:15s} | Cursor State: {engine.cursor_state} | Pos: {engine.current_screen_pos}")
    assert engine.latest_gesture == "Move Mouse", f"Expected Move Mouse, got {engine.latest_gesture}"
    assert engine.cursor_state == "MOVING"

    # Test 8: Anti-Drift Lock when preparing to pinch (pinch_left in [0.28, 0.45))
    pre_click_hand = create_mock_hand(
        index_tip_y=0.25, middle_tip_y=0.65, ring_tip_y=0.65, pinky_tip_y=0.65,
        thumb_tip=(0.43, 0.28) # getting close to index tip
    )
    engine.detector = MockDetector(pre_click_hand)
    _ = engine.process_bgr_frame(dummy_img.copy())
    print(f"8. Pre-Pinch Lock  -> Gesture: {engine.latest_gesture:26s} | Pinch L: {engine.latest_pinch_left:.2f} | Cursor State: {engine.cursor_state}")
    assert engine.cursor_state == "FROZEN"

    # Test 9: Relative Trackpad ("Clutching") Navigation Sequence
    print("\n--- Testing Relative Trackpad & Clutching Sequence ---")
    clutch_engine = VirtualMouseEngine(
        actions_enabled=False,
        alpha=0.35,
        tracking_mode="relative",
        sensitivity=1.8,
        use_acceleration=True,
    )
    # 1. Preset starting cursor position
    clutch_engine.cursor_x = 960.0
    clutch_engine.cursor_y = 540.0
    clutch_engine.current_screen_pos = (960, 540)
    assert clutch_engine.prev_index_pos is None, "Anchor should be None at start"

    # 2. First frame of Move Mouse at x=0.5 (Anchor Frame) -> zero jump
    hand_move_1 = create_mock_hand(index_tip_x=0.5, thumb_tip=(0.25, 0.50))
    clutch_engine.detector = MockDetector(hand_move_1)
    _ = clutch_engine.process_bgr_frame(dummy_img.copy())
    print(f"9a. Anchor Frame (x=0.5) -> Cursor: {clutch_engine.cursor_x:.1f}, {clutch_engine.cursor_y:.1f} | Anchor: {clutch_engine.prev_index_pos}")
    assert clutch_engine.latest_gesture == "Move Mouse"
    assert clutch_engine.cursor_state == "MOVING"
    assert clutch_engine.cursor_x == 960.0 and clutch_engine.cursor_y == 540.0, "Anchor frame must produce zero movement"
    assert clutch_engine.prev_index_pos is not None

    # 3. Move finger right to x=0.7 -> cursor moves right towards edge (> 1300)
    hand_move_2 = create_mock_hand(index_tip_x=0.7, thumb_tip=(0.25, 0.50))
    clutch_engine.detector = MockDetector(hand_move_2)
    _ = clutch_engine.process_bgr_frame(dummy_img.copy())
    print(f"9b. Move to x=0.7        -> Cursor: {clutch_engine.cursor_x:.1f}, {clutch_engine.cursor_y:.1f}")
    assert clutch_engine.cursor_x > 1300.0, f"Cursor should have moved right (> 1300), got {clutch_engine.cursor_x}"
    moved_x = clutch_engine.cursor_x

    # 4. Stop Mouse (Open Palm) -> cursor stays parked, anchor resets to None
    palm_hand = create_mock_hand(
        index_tip_y=0.2, middle_tip_y=0.2, ring_tip_y=0.2, pinky_tip_y=0.2,
        thumb_tip=(0.3, 0.3)
    )
    clutch_engine.detector = MockDetector(palm_hand)
    _ = clutch_engine.process_bgr_frame(dummy_img.copy())
    print(f"9c. Stop Mouse (Palm)    -> Cursor: {clutch_engine.cursor_x:.1f} | Anchor: {clutch_engine.prev_index_pos} | State: {clutch_engine.cursor_state}")
    assert clutch_engine.latest_gesture == "Stop Mouse"
    assert clutch_engine.cursor_state == "FROZEN"
    assert clutch_engine.cursor_x == moved_x, "Cursor must stay parked when stopped"
    assert clutch_engine.prev_index_pos is None, "Anchor must reset to None on stop"

    # 5. User re-centers hand to x=0.4 while parked (simulating clutch repositioning)
    # 6. Resume Move Mouse with finger at x=0.4 -> Anchor frame, zero jump!
    hand_move_3 = create_mock_hand(index_tip_x=0.4, thumb_tip=(0.20, 0.50))
    clutch_engine.detector = MockDetector(hand_move_3)
    _ = clutch_engine.process_bgr_frame(dummy_img.copy())
    print(f"9d. Resume at x=0.4      -> Cursor: {clutch_engine.cursor_x:.1f} (parked: {moved_x:.1f}) | Anchor: {clutch_engine.prev_index_pos}")
    assert clutch_engine.latest_gesture == "Move Mouse"
    assert clutch_engine.cursor_state == "MOVING"
    assert clutch_engine.cursor_x == moved_x, f"Clutch resume must produce ZERO jump! Expected {moved_x}, got {clutch_engine.cursor_x}"

    # 7. Move finger from x=0.4 to x=0.5 -> cursor smoothly continues moving further right
    hand_move_4 = create_mock_hand(index_tip_x=0.5, thumb_tip=(0.20, 0.50))
    clutch_engine.detector = MockDetector(hand_move_4)
    _ = clutch_engine.process_bgr_frame(dummy_img.copy())
    print(f"9e. Move x=0.4->0.5      -> Cursor: {clutch_engine.cursor_x:.1f}")
    assert clutch_engine.cursor_x > moved_x, f"Cursor should have moved further right! Got {clutch_engine.cursor_x} <= {moved_x}"

    print("\n✅ ALL GEOMETRIC GESTURE & CLUTCHING TESTS PASSED PERFECTLY!")

if __name__ == "__main__":
    run_tests()
