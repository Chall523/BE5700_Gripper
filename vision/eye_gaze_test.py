"""BE5700 webcam gaze test. Does NOT connect to Arduino or move motors."""
import argparse
from collections import deque
from pathlib import Path
import time
import cv2
import mediapipe as mp
import numpy as np

MODEL = Path(__file__).with_name('face_landmarker.task')
DWELL = 0.8
NAMES = ['CENTER', 'LEFT', 'RIGHT', 'UP', 'DOWN']
COMMANDS = {'LEFT':'R -1', 'RIGHT':'R 1', 'UP':'L 1', 'DOWN':'L -1'}


def eye_features(points, w, h):
    p = np.array([(q.x*w, q.y*h) for q in points])
    features, openings = [], []
    for a,b,top,bottom,iris in [(33,133,159,145,468),(362,263,386,374,473)]:
        axis = p[b]-p[a]
        width = np.linalg.norm(axis)
        if width < 12:
            return None, None, p
        u = axis/width
        if u[0] < 0:
            u = -u
        v = np.array([-u[1],u[0]])
        midpoint = (p[a]+p[b])/2
        delta = p[iris]-midpoint
        features.append([np.dot(delta,u)/width,np.dot(delta,v)/width])
        openings.append(abs(np.dot(p[bottom]-p[top],v))/width)
    return np.mean(features,axis=0), min(openings), p


def classify(feature, calibration):
    # Scale both axes using the user's own five calibration poses.
    center = calibration['CENTER']
    axes = np.column_stack(((calibration['RIGHT']-calibration['LEFT'])/2,
                            (calibration['DOWN']-calibration['UP'])/2))
    if np.min(np.linalg.svd(axes,compute_uv=False)) < .008:
        return 'RECALIBRATE'
    xy = np.linalg.solve(axes, feature-center)
    if np.max(np.abs(xy)) < .40:
        return 'CENTER'
    if np.max(np.abs(xy)) > 2.0 or min(abs(xy)) > .70*max(abs(xy)):
        return 'UNCERTAIN'
    if abs(xy[0]) > abs(xy[1]):
        return 'RIGHT' if xy[0] > 0 else 'LEFT'
    return 'DOWN' if xy[1] > 0 else 'UP'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera',type=int,default=0)
    args = parser.parse_args()
    if not MODEL.exists():
        raise SystemExit('Missing vision/face_landmarker.task. Download the model first.')
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=1)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        raise SystemExit('Webcam unavailable. Try --camera 1 or close other camera apps.')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    calibration = {}
    recent = deque(maxlen=12)
    center_opening = None
    pending, since, fired, neutral_since = None, 0., True, None
    last_command = 'None'
    last_stamp = -1
    print('Look at CENTER, LEFT, RIGHT, UP, DOWN in turn. Hold each pose, then press 1,2,3,4,5 respectively.')
    print('Keep your head still. X resets calibration. Q quits. No motors are connected.')
    try:
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame,1)
                h,w = frame.shape[:2]
                now = time.monotonic()
                stamp = max(last_stamp+1,int(now*1000)); last_stamp = stamp
                rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),stamp)
                valid = False
                if result.face_landmarks and len(result.face_landmarks[0]) >= 478:
                    feat,opening,p = eye_features(result.face_landmarks[0],w,h)
                    if feat is not None and opening >= max(.10,.48*(center_opening or .22)):
                        valid = True
                        recent.append((now,feat,opening))
                        for idx in (468,473):
                            cv2.circle(frame,tuple(np.rint(p[idx]).astype(int)),4,(0,255,0),-1)
                while recent and now-recent[0][0] > .7:
                    recent.popleft()
                if not valid:
                    recent.clear()
                gaze = 'NO TRACKING' if not valid else 'CALIBRATE'
                if valid and len(calibration)==5 and len(recent)>=5:
                    gaze = classify(np.median([r[1] for r in recent],axis=0),calibration)
                if gaze == 'CENTER':
                    pending = None
                    if neutral_since is None: neutral_since = now
                    if now-neutral_since >= .35: fired = False
                elif gaze in COMMANDS:
                    neutral_since = None
                    if pending != gaze: pending,since = gaze,now
                    if not fired and now-since >= DWELL:
                        last_command = COMMANDS[gaze]
                        print(f'WOULD SEND: {last_command} ({gaze})',flush=True)
                        fired = True
                else:
                    pending,neutral_since,fired = None,None,True
                cv2.rectangle(frame,(0,0),(w,100),(25,25,25),-1)
                for i,line in enumerate([f'Gaze: {gaze}   Last: {last_command}',
                          f'Calibration: {len(calibration)}/5 | 1 Center 2 Left 3 Right',
                          '4 Up 5 Down | X reset | Q quit | TEST ONLY']):
                    cv2.putText(frame,line,(8,25+i*29),cv2.FONT_HERSHEY_SIMPLEX,.53,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow('BE5700 Eye Gaze Test',frame)
                key = cv2.waitKey(1)&255
                if key in (ord('q'),27): break
                if key == ord('x'):
                    calibration.clear(); recent.clear(); center_opening=None
                    pending,neutral_since,fired=None,None,True
                if ord('1') <= key <= ord('5'):
                    name=NAMES[key-ord('1')]
                    if valid and len(recent)>=5 and now-recent[0][0]>=.15:
                        calibration[name]=np.median([r[1] for r in recent],axis=0)
                        if name=='CENTER': center_opening=float(np.median([r[2] for r in recent]))
                        print('Calibrated',name,calibration[name],flush=True)
                        pending,neutral_since,fired=None,None,True
                    else: print('Hold gaze steadily, then try again.',flush=True)
    finally:
        cap.release(); cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
