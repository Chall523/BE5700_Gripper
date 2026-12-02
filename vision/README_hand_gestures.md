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
- Peace sign (Victory): raise to the simulated UP setpoint (confidence threshold 0.60).
- Thumbs down (Thumb_Down): lower to the simulated DOWN setpoint (confidence threshold 0.75).
- Hold either lift gesture for 0.6 seconds, then show open palm for 0.4 seconds to rearm. A gesture requesting the current lift position does not issue another movement command.
- Fist: simulated START_GRIP (latched).
- Open palm: stop further rotation and rearm. Loss of tracking or two hands disarms.
C resets the simulated gripping latch. Q quits.
The left/right directions refer to the mirrored preview; actual robot polarity must be verified.
No model training required. The MediaPipe pretrained classifier handles peace sign/thumbs down/fist/palm, while finger landmark geometry handles pointing. Test all classes, including neutral poses, before hardware integration. No live webcam validation yet. Do not commit the downloaded model.
