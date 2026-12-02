"""BE5700 physical-target biointerface. Dry run: never opens a serial port."""
import argparse
from collections import deque
from pathlib import Path
import time
import cv2
import mediapipe as mp
import numpy as np

MODEL = Path(__file__).with_name("face_landmarker.task")
NAMES = ["CENTER", "LEFT", "RIGHT"]
DWELL = 0.65
REPEAT = 0.50
WINK_HOLD = 0.45
WINK_CLOSED = 0.60
WINK_OPEN = 0.72
REARM_OPEN = 0.40


def features(points, w, h):
    p = np.array([(q.x*w, q.y*h) for q in points])
    gaze, opening = [], []
    for a,b,top,bottom,iris in [(33,133,159,145,468),(362,263,386,374,473)]:
        axis = p[b]-p[a]
        width = np.linalg.norm(axis)
        if width < 12:
            return None
        u = axis/width
        if u[0] < 0:
            u = -u
        v = np.array([-u[1],u[0]])
        gaze.append(np.dot(p[iris]-(p[a]+p[b])/2,u)/width)
        opening.append(abs(np.dot(p[bottom]-p[top],v))/width)
    return float(np.mean(gaze)), np.array(opening), p


def classify(x, cal):
    center, left, right = (cal[k] for k in NAMES)
    dl, dr = left-center, right-center
    if dl*dr >= 0 or min(abs(dl),abs(dr)) < .012:
        return "RECALIBRATE"
    d = x-center
    ratio = d/(dr if d*dr >= 0 else dl)
    if ratio < .40:
        return "CENTER"
    if ratio > 2.0:
        return "UNCERTAIN"
    return "RIGHT" if d*dr >= 0 else "LEFT"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    if not MODEL.exists():
        raise SystemExit("Download vision/face_landmarker.task first.")
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=1)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        raise SystemExit("Webcam unavailable; try --camera 1.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    cal, recent = {}, deque(maxlen=15)
    baseline = None
    wink_since, wink_side, open_since = None, None, None
    wink_armed = False
    pending, since, last_step = None, 0., 0.
    neutral_since, ready = None, False
    rotation, lift = 45, "DOWN"  # simulated initial states only
    grip_requested, last = False, "None"
    stamp = -1
    previous_frame = None

    def log(command):
        print("WOULD SEND:", command, flush=True)
        return command

    print("TEST ONLY. Look at physical center, left, right targets; press 1, 2, 3.")
    print("Hold either eye closed for half a second to toggle lift. Space requests gripping. C clears test grip latch. X resets calibration; Q quits.")
    try:
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame,1)
                h,w = frame.shape[:2]
                now = time.monotonic()
                gap = previous_frame is not None and now-previous_frame > .35
                previous_frame = now
                stamp = max(stamp+1,int(now*1000))
                rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),stamp)
                f = None
                if result.face_landmarks and len(result.face_landmarks[0]) >= 478:
                    f = features(result.face_landmarks[0],w,h)
                calibrated = len(cal)==3 and baseline is not None
                wink_status = "Not armed"
                eye_status = "Eye opening: --"
                gaze = "NO TRACKING"
                valid_open = False
                if f is None or gap:
                    recent.clear()
                    wink_since = wink_side = open_since = None
                    wink_armed = False
                    ready = False; neutral_since = None
                else:
                    x, opening, p = f
                    if baseline is None:
                        valid_open = bool(np.all(opening > .10))
                    else:
                        ratio = opening / np.maximum(baseline, .01)
                        eye_status = f"Eye opening: {ratio[0]*100:.0f}% / {ratio[1]*100:.0f}%"
                        valid_open = bool(np.all(ratio > WINK_OPEN))
                        side = None
                        if ratio[0] < WINK_CLOSED and ratio[1] > WINK_OPEN:
                            side = 0
                        elif ratio[1] < WINK_CLOSED and ratio[0] > WINK_OPEN:
                            side = 1
                        if not calibrated or grip_requested:
                            wink_armed = False
                            wink_since = wink_side = open_since = None
                        elif valid_open:
                            wink_since = wink_side = None
                            if open_since is None:
                                open_since = now
                            if now-open_since >= REARM_OPEN:
                                wink_armed = True
                            wink_status = "Ready" if wink_armed else "Reopening"
                        elif side is not None and wink_armed:
                            open_since = None
                            if wink_side != side:
                                wink_since, wink_side = now, side
                            elapsed = now-wink_since
                            wink_status = f"Hold {min(elapsed/WINK_HOLD,1)*100:.0f}%"
                            if elapsed >= WINK_HOLD:
                                lift = "UP" if lift=="DOWN" else "DOWN"
                                last = log("LIFT_"+lift)
                                wink_armed = False
                                wink_since = wink_side = None
                                wink_status = "Triggered - reopen eyes"
                                ready = False; neutral_since = None
                        else:
                            wink_since = wink_side = open_since = None
                            wink_status = "Reopen both eyes" if not wink_armed else "No wink"
                    if valid_open:
                        recent.append((now,x,opening))
                        for idx in (468,473):
                            cv2.circle(frame,tuple(np.rint(p[idx]).astype(int)),4,(0,255,0),-1)
                        while recent and now-recent[0][0] > .5:
                            recent.popleft()
                        gaze = "CALIBRATE"
                        if calibrated and len(recent)>=4:
                            gaze = classify(float(np.median([r[1] for r in recent])),cal)
                    else:
                        recent.clear()
                        gaze = "WINK / EYES CLOSED"

                # Ignore rotation during eye closure or tracking loss.
                blocked = (not calibrated or not valid_open or grip_requested)
                if blocked:
                    pending = None; ready = False; neutral_since = None
                elif gaze == "CENTER":
                    pending = None
                    if neutral_since is None: neutral_since = now
                    if now-neutral_since >= .35: ready = True
                elif gaze in ("LEFT","RIGHT") and ready:
                    neutral_since = None
                    if pending != gaze: pending,since = gaze,now
                    if now-since >= DWELL and now-last_step >= REPEAT:
                        delta = -1 if gaze=="LEFT" else 1
                        if 30 <= rotation+delta <= 120:
                            rotation += delta
                            last = log("R "+str(delta))
                        last_step = now
                else:
                    pending = None; neutral_since = None; ready = False

                cv2.rectangle(frame,(0,0),(w,151),(25,25,25),-1)
                lines = [f"Gaze: {gaze} | Cal: {len(cal)}/3",
                         f"{eye_status} | Wink: {wink_status}",
                         f"Sim rotation: {rotation} | Lift: {lift} | Last: {last}",
                         "1 center  2 left  3 right  | Space grip",
                         "C clear grip latch | X reset | Q quit | TEST ONLY"]
                for i,line in enumerate(lines):
                    cv2.putText(frame,line,(8,24+i*29),cv2.FONT_HERSHEY_SIMPLEX,.49,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow("BE5700 Biointerface Test",frame)
                key = cv2.waitKey(1)&255
                if key in (ord("q"),27): break
                if key == ord("x"):
                    cal.clear(); recent.clear(); baseline=None
                    wink_since=wink_side=open_since=None; wink_armed=False
                    ready=False; pending=neutral_since=None
                if ord("1") <= key <= ord("3"):
                    name = NAMES[key-ord("1")]
                    if valid_open and len(recent)>=4 and now-recent[0][0]>=.15:
                        cal[name]=float(np.median([r[1] for r in recent]))
                        if name=="CENTER":
                            baseline=np.median([r[2] for r in recent],axis=0)
                        print("Calibrated",name,cal[name],flush=True)
                        ready=False; pending=neutral_since=None
                        wink_since=wink_side=open_since=None; wink_armed=False
                    else:
                        print("Hold gaze steadily with eyes open; retry.",flush=True)
                if key == 32 and calibrated and valid_open and not grip_requested:
                    grip_requested=True; last=log("START_GRIP")
                    ready=False; pending=neutral_since=None
                    wink_since=wink_side=open_since=None; wink_armed=False
                if key == ord("c"):
                    grip_requested=False; ready=False; pending=neutral_since=None
    finally:
        cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
