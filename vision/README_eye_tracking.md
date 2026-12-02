# Webcam eye tracking — BE5700

Windows, Python 3.11, laptop webcam. No Arduino or gripper required. This is a dry run only.

## Setup (PowerShell, from repository root)

If you already cloned the repository, run `git pull --ff-only`. Otherwise:

```powershell
git clone https://github.com/Chall523/BE5700_Gripper.git
cd BE5700_Gripper
```

Create an isolated Python environment (use Python 3.11):

```powershell
python --version
python -m venv .venv-eye
.\.venv-eye\Scripts\python.exe -m pip install -r vision/requirements-eye.txt
curl.exe --fail -L "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" -o vision/face_landmarker.task
.\.venv-eye\Scripts\python.exe vision/eye_gaze_test.py
```

If the wrong webcam opens, append `--camera 1` to the final command. Close other camera apps first. Do not install these packages in the existing bead-tracking environment.

## Calibration

Sit about 40–60 cm from the webcam in even front lighting, keep your head still, and click the webcam window. Hold each gaze for approximately one second before pressing the corresponding key.

| Key | Look |
|---|---|
| 1 | Center |
| 2 | Left |
| 3 | Right |
| 4 | Up |
| 5 | Down |
| X | Reset |
| Q | Quit |

After calibration, return to center, then look in one direction for at least 0.8 seconds. Return to center between commands. Terminal output should show WOULD SEND: R -1 (left), R 1 (right), L 1 (up), or L -1 (down). These are simulated commands, not actual motor movements.

## Test and report

Try each direction five times, returning to center each time. Note correct, incorrect, or missed commands. Check whether neutral gaze and blinks avoid issuing commands. Send a screenshot of the webcam overlay or terminal output and report any unreliable directions. No live webcam testing has been completed by the author.

Keep .venv-eye and the downloaded model out of Git. Webcam frames are processed locally by this script and are not saved.
