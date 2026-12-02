# Hand gesture biointerface
Webcam-only simulation. No Arduino or motors needed.
Use the existing .venv-eye environment and requirements-eye.txt.

From repository root in Windows PowerShell:
```powershell
git pull --ff-only
curl.exe --fail -L "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task" -o vision/gesture_recognizer.task
.\.venv-eye\Scripts\python.exe vision/hand_gesture_test.py
```
If the environment is missing, follow README_eye_tracking.md through dependency installation.
Append --camera 1 if the wrong camera opens.
Keep one hand visible, palm facing camera, and avoid covering the fingers.
Open palm for 0.4 seconds to arm. Hold a command for 0.6 seconds:
- Point sideways left/right with index extended and remaining fingers folded: incremental rotation.
- Thumbs up/down: simulated lift setpoint.
- Fist: simulated START_GRIP (latched).
- Open palm: stop further rotation and rearm. Loss of tracking or two hands disarms.
C resets the simulated gripping latch. Q quits.
The left/right directions refer to the mirrored preview; actual robot polarity must be verified.
No model training required. The MediaPipe pretrained classifier handles thumbs/fist/palm, while finger landmark geometry handles pointing. Test all classes, including neutral poses, before hardware integration. No live webcam validation yet. Do not commit the downloaded model.
