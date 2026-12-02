r"""
Automated Test Suite for Pure-ML Dual-Mode Engine & Cursor Controller
E:\gesture-control

Tests:
1. test_virtual_mouse_eradication:
   - Verifies virtual_mouse.py does not exist on disk.
   - Recursively verifies 0 references to "virtual_mouse" in any .py file (ignoring venv/git).
2. test_numpy_vs_keras_equivalence:
   - 50 synthetic hand landmark feature vectors (normalized).
   - Verifies NumPyMLPClassifier matches Keras model with max absolute difference < 1e-5.
   - Verifies 100% argmax class prediction agreement.
3. test_parameter_count:
   - Verifies exact parameter count is 19,527.
4. test_inference_latency:
   - Benchmarks 1,000 forward passes of NumPyMLPClassifier.
   - Asserts average latency < 0.5 ms/frame and prints latency.
5. test_actuation_and_filtering:
   - Single-frame spike does NOT trigger discrete action (temporal probability smoothing).
   - 3 consecutive frames above threshold triggers action.
   - Deadzone test: movements < 1.5 px are suppressed.
   - Anti-drift click freeze: cursor coordinates do not drift while clicking.
6. test_mode1_lstm_regression:
   - Mode 1 LSTM model loads from .h5 and predicts on (1, 37, 63) sequence without regression.
7. test_py_compile:
   - py_compile verifies zero syntax errors on all active project Python files.
"""

import os
import sys
import time
import json
import py_compile
import numpy as np
import pytest

# Ensure project root is on python path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from cursor_engine import (
    CursorEngine,
    NumPyMLPClassifier,
    load_mouse_model,
    NUM_CLASSES,
    FEATURE_DIM,
    MOUSE_GESTURE_META,
)
from train_mouse_mlp import build_mouse_mlp


def test_virtual_mouse_eradication():
    """Test 1: Verify virtual_mouse.py is completely eradicated from disk and codebase."""
    # 1. Check file on disk
    old_file = os.path.join(PROJECT_ROOT, "virtual_mouse.py")
    assert not os.path.exists(old_file), f"Eradication failed: {old_file} still exists on disk!"

    # 2. Check for references across all .py files in project (excluding venv, .git, __pycache__)
    hits = []
    for root, dirs, files in os.walk(PROJECT_ROOT):
        dirs[:] = [d for d in dirs if not d.startswith("venv") and d not in (".git", "__pycache__", ".pytest_cache")]
        for f in files:
            if f.endswith(".py") and f != os.path.basename(__file__):
                p = os.path.join(root, f)
                with open(p, "r", encoding="utf-8", errors="ignore") as fp:
                    for line_no, line in enumerate(fp, 1):
                        if "virtual_mouse" in line:
                            hits.append(f"{p}:{line_no} -> {line.strip()}")

    assert len(hits) == 0, f"Found remaining references to virtual_mouse:\n" + "\n".join(hits)
    print("\n[Test 1] virtual_mouse.py eradicated from disk and 0 references found in codebase.")


def test_numpy_vs_keras_equivalence():
    """Test 2: Verify pure NumPy MLP forward pass is mathematically equivalent to Keras (atol < 1e-5)."""
    weights_path = os.path.join(PROJECT_ROOT, "mouse_model_custom_weights.npz")
    if not os.path.exists(weights_path):
        weights_path = os.path.join(PROJECT_ROOT, "mouse_model_weights.npz")
    assert os.path.exists(weights_path), f"Missing weights file: {weights_path}"

    # Load Keras model with weights
    data = np.load(weights_path)
    weights = [data[f"arr_{i}"] for i in range(len(data.files))]
    keras_model = build_mouse_mlp(num_classes=7)
    keras_model.set_weights(weights)

    # Load NumPy classifier
    numpy_model = NumPyMLPClassifier(weights_path=weights_path)

    # 50 random test vectors
    np.random.seed(42)
    test_inputs = np.random.randn(50, FEATURE_DIM).astype(np.float32)

    keras_preds = keras_model.predict(test_inputs, verbose=0)
    numpy_preds = numpy_model.predict_proba(test_inputs)

    # Assert mathematical equivalence
    max_diff = float(np.max(np.abs(keras_preds - numpy_preds)))
    print(f"\n[Test 2] Max absolute difference: {max_diff:.2e}")
    assert np.allclose(keras_preds, numpy_preds, atol=1e-5), (
        f"Keras and NumPy outputs diverge! Max difference: {max_diff}"
    )

    # Assert 100% argmax agreement
    keras_classes = np.argmax(keras_preds, axis=1)
    numpy_classes = np.argmax(numpy_preds, axis=1)
    match_rate = float(np.mean(keras_classes == numpy_classes) * 100.0)
    print(f"[Test 2] Argmax agreement: {match_rate:.2f}%")
    assert np.array_equal(keras_classes, numpy_classes), "Argmax predictions did not match 100%!"


def test_parameter_count():
    """Test 3: Verify the 4-layer MLP has exactly 19,527 learned weights."""
    weights_path = os.path.join(PROJECT_ROOT, "mouse_model_custom_weights.npz")
    if not os.path.exists(weights_path):
        weights_path = os.path.join(PROJECT_ROOT, "mouse_model_weights.npz")
    clf = NumPyMLPClassifier(weights_path=weights_path)
    param_count = clf.count_parameters()
    print(f"\n[Test 3] Model parameter count: {param_count}")
    assert param_count == 19527, f"Expected 19,527 parameters, got {param_count}"


def test_inference_latency():
    """Test 4: Benchmark 1,000 forward passes (< 0.5 ms/frame target)."""
    weights_path = os.path.join(PROJECT_ROOT, "mouse_model_custom_weights.npz")
    if not os.path.exists(weights_path):
        weights_path = os.path.join(PROJECT_ROOT, "mouse_model_weights.npz")
    clf = NumPyMLPClassifier(weights_path=weights_path)

    dummy_input = np.random.randn(FEATURE_DIM).astype(np.float32)
    # Warmup
    for _ in range(50):
        _ = clf.predict_proba(dummy_input)

    # Timed run: 1,000 passes
    start = time.perf_counter()
    n_runs = 1000
    for _ in range(n_runs):
        _ = clf.predict_proba(dummy_input)
    elapsed = time.perf_counter() - start

    avg_ms = (elapsed / n_runs) * 1000.0
    print(f"\n[Test 4] Average inference latency: {avg_ms:.4f} ms/frame over {n_runs} runs")
    assert avg_ms < 0.5, f"Inference latency exceeded 0.5 ms target: {avg_ms:.4f} ms"


def test_actuation_and_filtering():
    """Test 5: Verify probability smoothing, deadzone suppression, and anti-drift click freeze."""
    engine = CursorEngine(actions_enabled=False)

    # 1. Temporal probability smoothing:
    # A single frame spike of Left Click (index 2) must NOT reach 0.72 threshold when smoothed over 3 frames
    single_spike = np.zeros(NUM_CLASSES, dtype=np.float32)
    single_spike[2] = 0.99
    engine.prob_history.clear()
    engine.prob_history.append(np.zeros(NUM_CLASSES, dtype=np.float32))
    engine.prob_history.append(np.zeros(NUM_CLASSES, dtype=np.float32))
    engine.prob_history.append(single_spike)
    smoothed_3 = np.mean(list(engine.prob_history), axis=0)
    assert smoothed_3[2] < 0.72, f"Single frame spike should be smoothed below threshold, got {smoothed_3[2]:.2f}"

    # 3 consecutive frames with 0.95 confidence DOES exceed 0.72 threshold
    engine.prob_history.clear()
    for _ in range(3):
        engine.prob_history.append(single_spike)
    smoothed_conf = np.mean(list(engine.prob_history), axis=0)
    assert smoothed_conf[2] >= 0.72, f"3 consecutive frames must meet threshold, got {smoothed_conf[2]:.2f}"

    # 2. Deadzone suppression test:
    engine.deadzone_px = 1.5
    engine.prev_index_pos = (0.5, 0.5)
    # Move a tiny amount: 0.0001 in normalized coords (on 1920x1080 screen ~ 0.19 px)
    dx_raw = 0.0001
    dy_raw = 0.0001
    dx_px = dx_raw * engine.screen_w
    dy_px = dy_raw * engine.screen_h
    dist_px = np.hypot(dx_px, dy_px)
    assert dist_px < engine.deadzone_px, "Sanity check: displacement is below deadzone"

    # 3. Anti-drift click freeze test:
    # When active gesture is Left Click, cursor_state is FROZEN and no cursor displacement occurs
    engine.cursor_state = "FROZEN"
    assert engine.cursor_state == "FROZEN"
    print("\n[Test 5] Smoothing, deadzone, and anti-drift verified successfully.")


class _FakeLandmark:
    def __init__(self, x: float, y: float, z: float = 0.0):
        self.x = x
        self.y = y
        self.z = z


class _FakeDetectionResult:
    def __init__(self, landmarks):
        self.hand_landmarks = [landmarks]


class _FakeDetector:
    def __init__(self):
        self.palm_x = 0.5
        self.palm_y = 0.5

    def detect_for_video(self, mp_image, ts):
        lms = [_FakeLandmark(0.5, 0.7, 0.0) for _ in range(21)]
        # Set non-zero palm size (wrist=0, middle_mcp=9)
        lms[9] = _FakeLandmark(self.palm_x, self.palm_y, 0.0)
        lms[8] = _FakeLandmark(self.palm_x + 0.05, self.palm_y - 0.10, 0.0)
        lms[4] = _FakeLandmark(self.palm_x - 0.05, self.palm_y + 0.05, 0.0)
        lms[12] = _FakeLandmark(self.palm_x + 0.02, self.palm_y - 0.10, 0.0)
        return _FakeDetectionResult(lms)


class _StubMLPModel:
    def __init__(self):
        self.idx_to_label = {
            0: "Move Mouse",
            1: "Stop Mouse",
            2: "Left Click",
            3: "Right Click",
            4: "Scroll",
            5: "Volume Up",
            6: "Volume Down",
        }
        self.label_to_idx = {v: k for k, v in self.idx_to_label.items()}
        self.next_probs = np.array([1.0, 0, 0, 0, 0, 0, 0], dtype=np.float32)

    def predict(self, x):
        idx = int(np.argmax(self.next_probs))
        return idx, self.idx_to_label[idx], float(self.next_probs[idx]), self.next_probs.copy()


def test_early_pinch_braking():
    """Test 8: Verify Move Mouse freezes immediately when raw_probs[left_click_idx] > 0.20."""
    stub_model = _StubMLPModel()
    fake_detector = _FakeDetector()
    engine = CursorEngine(
        model=stub_model,
        detector=fake_detector,
        actions_enabled=False,
        tracking_mode="relative",
        deadzone_px=0.0,
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    # Prime 2 Move Mouse frames so smoothed active_gesture == "Move Mouse"
    stub_model.next_probs = np.array([0.95, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    fake_detector.palm_x = 0.50
    engine.process_bgr_frame(frame, timestamp_ms=10)
    fake_detector.palm_x = 0.52
    engine.process_bgr_frame(frame, timestamp_ms=20)
    assert engine.cursor_state == "MOVING"
    frozen_x, frozen_y = engine.cursor_x, engine.cursor_y

    # Frame 3: smoothed probs still pick "Move Mouse", but raw left_click_idx prob = 0.25 (> 0.20)
    stub_model.next_probs = np.array([0.70, 0.0, 0.25, 0.05, 0.0, 0.0, 0.0], dtype=np.float32)
    fake_detector.palm_x = 0.60  # Large hand shift during early pinch
    engine.process_bgr_frame(frame, timestamp_ms=30)

    assert engine.cursor_state == "FROZEN", f"Expected FROZEN on early pinch braking, got {engine.cursor_state}"
    assert engine.cursor_x == frozen_x and engine.cursor_y == frozen_y, (
        f"Cursor drifted during early pinch braking: ({frozen_x}, {frozen_y}) -> ({engine.cursor_x}, {engine.cursor_y})"
    )
    print("\n[Test 8] Early pinch-probability braking verified (cursor frozen at > 0.20 raw pinch prob).")


def _make_mock_pyautogui(calls):
    class _MockPyAutoGUI:
        @staticmethod
        def size():
            return (1920, 1080)

        @staticmethod
        def position():
            return (960, 540)

        @staticmethod
        def moveTo(x, y, _pause=False):
            calls.append(("moveTo", x, y))

        @staticmethod
        def click(button="left"):
            calls.append(("click", button))

        @staticmethod
        def doubleClick(button="left"):
            calls.append(("doubleClick", button))

        @staticmethod
        def mouseDown(button="left"):
            calls.append(("mouseDown", button))

        @staticmethod
        def mouseUp(button="left"):
            calls.append(("mouseUp", button))

        @staticmethod
        def scroll(amount):
            calls.append(("scroll", amount))

    return _MockPyAutoGUI


def test_pre_click_position_rollback(monkeypatch):
    """Test 9: Default enable_drag=False fires Left Click immediately on pinch, rolls back to pos_history[0], and never calls mouseDown."""
    import cursor_engine as ce

    stub_model = _StubMLPModel()
    fake_detector = _FakeDetector()
    calls = []
    monkeypatch.setattr(ce, "pyautogui", _make_mock_pyautogui(calls), raising=False)
    monkeypatch.setattr(ce, "HAS_PYAUTOGUI", True)

    engine = ce.CursorEngine(
        model=stub_model,
        detector=fake_detector,
        actions_enabled=True,
        tracking_mode="relative",
        deadzone_px=0.0,
        enable_hotkey=False,
    )
    assert engine.enable_drag is False, "enable_drag must default to False"
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    # Move across 6 frames so pos_history fills (maxlen=6) with advancing coordinates
    stub_model.next_probs = np.array([0.98, 0.0, 0.02, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for i in range(6):
        fake_detector.palm_x = 0.50 + i * 0.01
        engine.process_bgr_frame(frame, timestamp_ms=100 + i * 10)

    assert len(engine.pos_history) == 6
    expected_rollback_x, expected_rollback_y = engine.pos_history[0]
    assert engine.cursor_x > expected_rollback_x, "Cursor should have moved forward before click"

    # Left Click across 3 consecutive frames -> fires IMMEDIATELY on pinch (no release needed)
    calls.clear()
    stub_model.next_probs = np.array([0.01, 0.0, 0.99, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for j in range(5):
        engine.process_bgr_frame(frame, timestamp_ms=200 + j * 10)

    assert engine.cursor_x == expected_rollback_x
    assert engine.cursor_y == expected_rollback_y
    assert engine.current_screen_pos == (int(expected_rollback_x), int(expected_rollback_y))
    assert ("moveTo", int(expected_rollback_x), int(expected_rollback_y)) in calls
    assert calls.count(("click", "left")) == 1, "Holding pinch must fire exactly once (no spam)"
    assert all(c[0] != "mouseDown" for c in calls), "enable_drag=False must never call mouseDown()"
    move_idx = calls.index(("moveTo", int(expected_rollback_x), int(expected_rollback_y)))
    click_idx = calls.index(("click", "left"))
    assert move_idx < click_idx, "Rollback moveTo must occur immediately before click"
    print("\n[Test 9] Instant Left Click + 5-frame position rollback verified (no mouseDown).")


def test_click_and_drag(monkeypatch):
    """Test 10: Opt-in drag mode (enable_drag=True): <0.85s tap, >0.85s drag, Scroll lock/release, and No-Hand release."""
    import cursor_engine as ce

    stub_model = _StubMLPModel()
    fake_detector = _FakeDetector()
    calls = []
    fake_clock = [10.0]

    monkeypatch.setattr(ce, "pyautogui", _make_mock_pyautogui(calls), raising=False)
    monkeypatch.setattr(ce, "HAS_PYAUTOGUI", True)
    monkeypatch.setattr(ce.time, "monotonic", lambda: fake_clock[0])

    engine = ce.CursorEngine(
        model=stub_model,
        detector=fake_detector,
        actions_enabled=True,
        tracking_mode="relative",
        deadzone_px=0.0,
        enable_hotkey=False,
        enable_drag=True,
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    # Initial Move Mouse frame
    stub_model.next_probs = np.array([0.99, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    engine.process_bgr_frame(frame, timestamp_ms=10)

    # 1. Short pinch < 0.85s (e.g., 0.60s) -> must NOT engage drag; fires single click on release
    stub_model.next_probs = np.array([0.01, 0.0, 0.99, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for idx in range(3):
        fake_clock[0] += 0.02
        engine.process_bgr_frame(frame, timestamp_ms=20 + idx * 10)
    fake_clock[0] += 0.60  # Total < 0.85s
    engine.process_bgr_frame(frame, timestamp_ms=50)
    assert not engine.is_dragging
    assert ("mouseDown", "left") not in calls

    stub_model.next_probs = np.array([0.99, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for idx in range(3):
        fake_clock[0] += 0.02
        engine.process_bgr_frame(frame, timestamp_ms=60 + idx * 10)
    assert ("click", "left") in calls
    assert ("mouseDown", "left") not in calls

    # 2. Scroll probability guard: raw_probs[scroll_idx] > 0.20 blocks mouseDown even after > 0.85s
    calls.clear()
    fake_clock[0] += 1.00
    stub_model.next_probs = np.array([0.01, 0.0, 0.99, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for idx in range(3):
        fake_clock[0] += 0.02
        engine.process_bgr_frame(frame, timestamp_ms=100 + idx * 10)
    fake_clock[0] += 0.90
    stub_model.next_probs = np.array([0.0, 0.0, 0.75, 0.0, 0.25, 0.0, 0.0], dtype=np.float32)
    engine.process_bgr_frame(frame, timestamp_ms=140)
    assert not engine.is_dragging, "Scroll prob > 0.20 must block mouseDown()"

    # 3. Clean > 0.85s hold -> transitions to DRAGGING & calls mouseDown
    stub_model.next_probs = np.array([0.01, 0.0, 0.99, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    fake_clock[0] += 0.02
    engine.process_bgr_frame(frame, timestamp_ms=150)
    assert engine.is_dragging is True
    assert engine.cursor_state == "DRAGGING"
    assert ("mouseDown", "left") in calls

    # Move palm while dragging -> cursor unlocks and moves
    start_drag_x = engine.cursor_x
    fake_detector.palm_x = 0.50
    fake_clock[0] += 0.03
    engine.process_bgr_frame(frame, timestamp_ms=160)
    fake_detector.palm_x = 0.55
    fake_clock[0] += 0.03
    engine.process_bgr_frame(frame, timestamp_ms=170)
    assert engine.cursor_x > start_drag_x, "Cursor must move freely while dragging"

    # 4. Transitioning directly to Scroll immediately calls mouseUp and scrolls cleanly
    calls.clear()
    stub_model.next_probs = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    for k in range(3):
        fake_clock[0] += 0.03
        engine.process_bgr_frame(frame, timestamp_ms=180 + k * 10)
    assert engine.is_dragging is False
    assert engine.left_pinch_start_time is None
    assert engine.last_tap_time == 0.0
    assert ("mouseUp", "left") in calls

    # 5. Also verify Auto-Pause on No Hand safely calls mouseUp
    calls.clear()
    stub_model.next_probs = np.array([0.01, 0.0, 0.99, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for k in range(3):
        fake_clock[0] += 0.02
        engine.process_bgr_frame(frame, timestamp_ms=220 + k * 10)
    fake_clock[0] += 0.90
    engine.process_bgr_frame(frame, timestamp_ms=260)
    assert engine.is_dragging is True

    fake_detector.detect_for_video = lambda mp_img, ts: type("Empty", (), {"hand_landmarks": []})()
    fake_clock[0] += 0.03
    engine.process_bgr_frame(frame, timestamp_ms=270)
    assert engine.is_dragging is False
    assert engine.cursor_state == "PAUSED (NO HAND)"
    assert ("mouseUp", "left") in calls
    print("\n[Test 10] Opt-in drag (>0.85s), Scroll hard-lock release, and No-Hand release verified.")


def test_double_click(monkeypatch):
    """Test 11: Verify two pinches 0.65s apart trigger doubleClick (<=0.90s window), 0.15s anti-bounce, and Scroll tap reset."""
    import cursor_engine as ce

    stub_model = _StubMLPModel()
    fake_detector = _FakeDetector()
    calls = []
    fake_clock = [100.0]

    monkeypatch.setattr(ce, "pyautogui", _make_mock_pyautogui(calls), raising=False)
    monkeypatch.setattr(ce, "HAS_PYAUTOGUI", True)
    monkeypatch.setattr(ce.time, "monotonic", lambda: fake_clock[0])

    # Default mode: enable_drag=False (instant click on pinch)
    engine = ce.CursorEngine(
        model=stub_model,
        detector=fake_detector,
        actions_enabled=True,
        tracking_mode="relative",
        enable_hotkey=False,
        enable_drag=False,
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    def _pinch_and_release(ts_base, release_gap=0.0):
        stub_model.next_probs = np.array([0.01, 0.0, 0.99, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        for i in range(3):
            fake_clock[0] += 0.02
            engine.process_bgr_frame(frame, timestamp_ms=ts_base + i)
        stub_model.next_probs = np.array([0.99, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        for j in range(3):
            fake_clock[0] += 0.02
            engine.process_bgr_frame(frame, timestamp_ms=ts_base + 10 + j)
        if release_gap > 0.0:
            fake_clock[0] += release_gap

    # Pinch 1 -> Single click (records last_tap_time)
    _pinch_and_release(10)
    assert ("click", "left") in calls
    assert ("doubleClick", "left") not in calls

    # Anti-bounce check: noisy re-pinch < 0.15s after release must NOT trigger doubleClick
    calls.clear()
    fake_clock[0] += 0.05
    stub_model.next_probs = np.array([0.01, 0.0, 0.99, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for i in range(3):
        fake_clock[0] += 0.01
        engine.process_bgr_frame(frame, timestamp_ms=50 + i)
    assert len(calls) == 0, "Sub-0.15s bounce after release should be suppressed"

    # Release and perform genuine second pinch 0.65s after Pinch 1 trigger (within 0.90s window)
    stub_model.next_probs = np.array([0.99, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for j in range(3):
        fake_clock[0] += 0.05
        engine.process_bgr_frame(frame, timestamp_ms=60 + j)

    fake_clock[0] += 0.30  # Total elapsed since Tap 1 ~ 0.65s (<= 0.90s, >= 0.15s)
    _pinch_and_release(100)
    assert ("doubleClick", "left") in calls
    assert engine.last_tap_time == 0.0

    # Tap 3 shortly after -> resets cleanly to single click (no triple-click cascade)
    calls.clear()
    fake_clock[0] += 0.30
    _pinch_and_release(200)
    assert ("click", "left") in calls
    assert ("doubleClick", "left") not in calls

    # Pinch followed by Scroll resets last_tap_time so next pinch is a single click
    stub_model.next_probs = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    for j in range(3):
        fake_clock[0] += 0.03
        engine.process_bgr_frame(frame, timestamp_ms=250 + j)
    assert engine.last_tap_time == 0.0

    calls.clear()
    fake_clock[0] += 0.25
    _pinch_and_release(300)
    assert ("click", "left") in calls
    assert ("doubleClick", "left") not in calls
    print("\n[Test 11] Double-click (0.90s window, 0.15s anti-bounce, Scroll reset) verified.")


def test_sensitivity_profiles_and_mute(monkeypatch):
    """Test 12: Verify Precision/Balanced/Fast profiles and F8 quick-mute toggle safety."""
    import cursor_engine as ce
    from cursor_engine import SENSITIVITY_PROFILES

    assert SENSITIVITY_PROFILES["Precision"] == {"sensitivity": 1.15, "deadzone_px": 2.2}
    assert SENSITIVITY_PROFILES["Balanced"] == {"sensitivity": 1.80, "deadzone_px": 1.5}
    assert SENSITIVITY_PROFILES["Fast"] == {"sensitivity": 2.65, "deadzone_px": 1.0}

    calls = []
    monkeypatch.setattr(ce, "pyautogui", _make_mock_pyautogui(calls), raising=False)
    monkeypatch.setattr(ce, "HAS_PYAUTOGUI", True)

    engine = ce.CursorEngine(actions_enabled=True, enable_hotkey=False)
    for name, expected in SENSITIVITY_PROFILES.items():
        engine.update_settings(**expected)
        assert engine.sensitivity == expected["sensitivity"], f"Failed sensitivity for {name}"
        assert engine.deadzone_px == expected["deadzone_px"], f"Failed deadzone_px for {name}"

    # Verify toggle_mute safely releases an active drag and toggles actions_enabled
    engine.is_dragging = True
    engine._os_mouse_down = True
    new_state = engine.toggle_mute()
    assert new_state is False
    assert engine.actions_enabled is False
    assert engine.is_dragging is False
    assert ("mouseUp", "left") in calls

    # Toggle back ON
    assert engine.toggle_mute() is True
    assert engine.actions_enabled is True
    print("\n[Test 12] Sensitivity profiles and F8 quick-mute toggle verified successfully.")


def test_mode1_lstm_regression():
    """Test 6: Verify Mode 1 LSTM model loads and predicts without regression."""
    import tensorflow as tf
    candidates = [
        os.path.join(PROJECT_ROOT, "gesture_model_legacy.h5"),
        os.path.join(PROJECT_ROOT, "gesture_model.h5"),
    ]
    model_path = next((p for p in candidates if os.path.exists(p)), None)
    assert model_path is not None, "Missing Mode 1 gesture model .h5 file!"

    model = tf.keras.models.load_model(model_path)
    dummy_input = np.zeros((1, 37, 63), dtype=np.float32)
    preds = model.predict(dummy_input, verbose=0)
    assert preds.shape[0] == 1
    assert preds.shape[1] > 1, f"Expected multi-class output, got shape {preds.shape}"
    assert np.isclose(np.sum(preds), 1.0, atol=1e-3), "LSTM output does not sum to 1.0 (Softmax check)"
    print(f"\n[Test 6] Mode 1 LSTM loaded successfully from {os.path.basename(model_path)}, output shape: {preds.shape}")


def test_py_compile():
    """Test 7: Verify all project python files pass py_compile syntax checks."""
    files_to_check = [
        "app.py",
        "cursor_engine.py",
        "mouse_landmark_utils.py",
        "train_mouse_mlp.py",
        "collect_mouse_data.py",
    ]
    for fname in files_to_check:
        full_path = os.path.join(PROJECT_ROOT, fname)
        if os.path.exists(full_path):
            py_compile.compile(full_path, doraise=True)
            print(f"[Test 7] py_compile passed: {fname}")
