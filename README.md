# ✋ Real-Time Gesture Control System

A real-time hand gesture recognition system that uses your webcam to detect hand gestures and control your computer hands-free.

---

## 🚀 Key Technologies
- **MediaPipe Hand Landmarker** (`hand_landmarker.task`): 21 hand landmarks extracted per frame in 3D.
- **LSTM Deep Learning Model** (TensorFlow / Keras): Classifies 37-frame temporal sequences into 10 gesture classes.
- **Streamlit & Streamlit-WebRTC**: Local browser-based UI with real-time video stream processing and visual HUD overlay.
- **PyAutoGUI**: Translates recognized hand gestures into system-level keyboard shortcuts and mouse actions.

---

## 📁 Project Structure

```text
gesture-control/
├── app.py                      # Real-time Streamlit application with WebRTC & HUD
├── gesture_model.h5            # Trained LSTM model (Keras 2 / TensorFlow 2.13 format)
├── gesture_model_legacy.h5     # Equivalent legacy Keras model
├── hand_landmarker.task        # MediaPipe Tasks vision model asset
├── label_mapping.json          # Index-to-gesture name dictionary
├── test_model.py               # Verification script for model inference
├── verify_data.py              # Script to inspect and validate dataset shapes
├── training_curves.png         # Model training loss/accuracy curves
├── requirements.txt            # Pinned, tested dependency configuration
├── X_train.npy / y_train.npy   # Preprocessed training dataset
├── X_val.npy / y_val.npy       # Preprocessed validation dataset
└── README.md
```

---

## 🎮 Gesture Mappings & Controls

| Gesture | Action | Shortcut / Trigger |
| :--- | :--- | :--- |
| **Swiping Left** | Previous Browser Tab | `Ctrl + Shift + Tab` |
| **Swiping Right** | Next Browser Tab | `Ctrl + Tab` |
| **Swiping Up** | Scroll Up | `pyautogui.scroll(300)` |
| **Swiping Down** | Scroll Down | `pyautogui.scroll(-300)` |
| **Thumb Up** | Press Enter | `Enter` |
| **Thumb Down** | Press Escape | `Esc` |
| **Stop Sign** | Play / Pause | `Space` |
| **Zooming In (2 Fingers)** | Zoom In | `Ctrl + +` |
| **Zooming Out (2 Fingers)** | Zoom Out | `Ctrl + -` |
| **Doing other things** | Idle / Ignore | *No Action* |

---

## 🛠️ Setup & Installation

### Prerequisites
- **Python 3.10** (Recommended)
- A working webcam

### 1. Clone the Repository
```powershell
git clone https://github.com/Hanzalajv/gesture-control.git
cd gesture-control
```

### 2. Create and Activate Virtual Environment
```powershell
# Windows
py -3.10 -m venv venv
.\venv\Scripts\activate

# Linux / macOS
python3.10 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 4. Verify Model & Environment
```powershell
python test_model.py
```
Expected output:
```text
Loading model from: gesture_model_legacy.h5
Model loaded successfully
Input shape: (None, 37, 63)
Output shape: (None, 10)
Validation accuracy on X_val.npy: 74.60%
```

---

## 🖥️ Running the Application

Launch the Streamlit app:
```powershell
streamlit run app.py
```

1. Open `http://localhost:8501` in your browser.
2. In the webcam section, click **START** to initialize the video feed.
3. Bring your hand into the frame and perform gestures smoothly.
4. Use the sidebar to:
   - Toggle **PyAutoGUI Actions** on/off (safely test gestures without typing).
   - Adjust **Confidence Threshold** (default: 0.70).
   - Adjust **Action Cooldown** (default: 1.5s) to prevent double triggers.
   - Toggle **Hand Landmarks & HUD** overlay.

> **Safety Fail-safe:** If PyAutoGUI does unexpected mouse movements, move your physical mouse cursor into any corner of the screen to trigger the safety abort.
