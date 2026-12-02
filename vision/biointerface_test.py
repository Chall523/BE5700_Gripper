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
BLINK_WINDOW = 2.3
BLINK_GAP = 0.75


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
    closed_at, last_blink = None, None
    blinks = deque()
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
    print("Three quick blinks toggle lift. Space requests gripping. C clears test grip latch. X resets calibration; Q quits.")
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
                while blinks and now-blinks[0] > BLINK_WINDOW:
                    blinks.popleft()
                if last_blink is not None and now-last_blink > BLINK_GAP:
                    blinks.clear()
                gaze = "NO TRACKING"
                valid_open = False
                if f is None or gap:
                    recent.clear(); blinks.clear()
                    closed_at = last_blink = None
                    ready = False; neutral_since = None
                else:
                    x, opening, p = f
                    if baseline is None:
                        valid_open = bool(np.all(opening > .10))
                    else:
                        ratio = opening / baseline
                        valid_open = bool(np.all(ratio > .75))
                        both_closed = bool(np.all(ratio < .55))
                        if both_closed and closed_at is None:
                            closed_at = now
                        if valid_open and closed_at is not None:
                            duration = now-closed_at
                            closed_at = None
                            if calibrated and not grip_requested and .06 <= duration <= .55:
                                if last_blink is not None and now-last_blink > BLINK_GAP:
                                    blinks.clear()
                                blinks.append(now); last_blink = now
                                print("Blink",len(blinks),"/3",flush=True)
                                if len(blinks)==3:
                                    lift = "UP" if lift=="DOWN" else "DOWN"
                                    last = log("LIFT_"+lift)
                                    blinks.clear()
                                    ready = False; neutral_since = None
                            else:
                                blinks.clear(); last_blink = None
                        if closed_at is not None and now-closed_at > .55:
                            blinks.clear(); last_blink = None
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
                        gaze = "BLINK / EYES CLOSED"

                # Ignore rotation during a blink sequence or after loss of tracking.
                blocked = (not calibrated or not valid_open or closed_at is not None
                           or (last_blink is not None and now-last_blink <= BLINK_GAP)
                           or grip_requested)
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

                cv2.rectangle(frame,(0,0),(w,125),(25,25,25),-1)
                lines = [f"Gaze: {gaze} | Cal: {len(cal)}/3 | Blink: {len(blinks)}/3",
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
                    closed_at=last_blink=None; blinks.clear()
                    ready=False; pending=neutral_since=None
                if ord("1") <= key <= ord("3"):
                    name = NAMES[key-ord("1")]
                    if valid_open and len(recent)>=4 and now-recent[0][0]>=.15:
                        cal[name]=float(np.median([r[1] for r in recent]))
                        if name=="CENTER":
                            baseline=np.median([r[2] for r in recent],axis=0)
                        print("Calibrated",name,cal[name],flush=True)
                        ready=False; pending=neutral_since=None; blinks.clear(); closed_at=last_blink=None
                    else:
                        print("Hold gaze steadily with eyes open; retry.",flush=True)
                if key == 32 and calibrated and valid_open and not grip_requested:
                    grip_requested=True; last=log("START_GRIP")
                    ready=False; pending=neutral_since=None; blinks.clear()
                if key == ord("c"):
                    grip_requested=False; ready=False; pending=neutral_since=None
    finally:
        cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
