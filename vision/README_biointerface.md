# Physical-target biointerface (V3: wink)
This is a webcam-only dry run. No serial port or motor is opened.

Use the same installation steps in [README_eye_tracking.md](README_eye_tracking.md), but run:
```powershell
.\.venv-eye\Scripts\python.exe vision/biointerface_test.py
```
Append `--camera 1` if needed. Place the webcam facing the operator near the robot, so the robot and camera are in roughly the same viewing direction. Use three stationary physical targets: center of robot, left side, right side. Keep your head relatively still and eyes visible. No need to look at the screen except to see setup/status. The OpenCV window must have keyboard focus.

Hold each gaze for one second and press 1 (center), 2 (left), 3 (right). Return to center before beginning. Look left/right to simulate one-degree rotation commands, repeated at most twice per second after a 0.65-second dwell. Center holds. The simulated limits are 30–120 degrees, matching current repository firmware; direction polarity still needs a hardware test.

Close either eye while keeping the other open for approximately half a second. The overlay shows each eye's opening as a percentage of its calibrated open-eye baseline and a wink hold indicator. A wink toggles simulated LIFT_UP/LIFT_DOWN once; open both eyes for 0.4 seconds before repeating. Ordinary two-eye blinks should not toggle lift. Actual lift angles need physical calibration. Return to center after eye closure or tracking loss to resume rotation.

Press Space once to simulate START_GRIP. C clears the grip request for another dry-run test. While gripping is latched, rotation and lift are blocked. X resets calibration, Q quits. Thumbs-up is a future option, not implemented.

Test five left/right trials each, five deliberate winks (alternating up/down), ten ordinary blinks, and five spacebar requests. Check that face loss and neutral gaze do not move the simulated rotation. Report false commands and missed commands. No live camera or hardware validation yet.
