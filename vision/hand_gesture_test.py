"""Webcam hand gesture biointerface. Simulation only; no serial or motor commands."""
import argparse
from pathlib import Path
import time
import cv2
import mediapipe as mp
import numpy as np

MODEL = Path(__file__).with_name("gesture_recognizer.task")
DWELL = 0.6
REPEAT = 0.35
CONFIDENCE = 0.75
VICTORY_CONFIDENCE = 0.60
EDGES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
         (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
         (13,17),(0,17),(17,18),(18,19),(19,20)]


def angle(a,b,c):
    u,v = a-b,c-b
    return np.degrees(np.arccos(np.clip(np.dot(u,v)/max(np.linalg.norm(u)*np.linalg.norm(v),1e-8),-1,1)))


def interpret(points, world, label, score):
    if label == "Open_Palm" and score >= CONFIDENCE:
        return "STOP"
    if label == "Victory" and score >= VICTORY_CONFIDENCE:
        return "UP"
    if label == "Thumb_Down" and score >= CONFIDENCE:
        return "DOWN"
    # Sideways index pointing: straight index, three folded fingers.
    index = angle(world[5],world[6],world[8])
    folded = sum(angle(world[i],world[i+1],world[i+3]) < 120 for i in (9,13,17))
    dx,dy = points[8]-points[5]
    palm = max(np.linalg.norm(points[9]-points[0]),1)
    if index > 155 and folded == 3 and abs(dx)>1.5*abs(dy) and abs(dx)>.65*palm:
        return "LEFT" if dx<0 else "RIGHT"
    if score < CONFIDENCE:
        return "NEUTRAL"
    return {"Closed_Fist":"GRIP",
            "Open_Palm":"STOP"}.get(label,"NEUTRAL")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--camera",type=int,default=0)
    args=parser.parse_args()
    if not MODEL.exists():
        raise SystemExit("Download vision/gesture_recognizer.task using README_hand_gestures.md.")
    opts=mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=2)
    cap=cv2.VideoCapture(args.camera,cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        raise SystemExit("Webcam unavailable. Try --camera 1.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    rotation,lift=45,"DOWN"
    pending,since,last_step=None,0.,0.
    neutral_since=None
    armed=False
    fired=False
    grip=False
    last="None"
    stamp=-1
    previous=None
    print("TEST ONLY. Open palm to arm; point left/right, peace sign to raise, thumbs down to lower, fist to grip.")
    print("Open palm stops new commands. C resets simulated grip. Q quits.")
    try:
        with mp.tasks.vision.GestureRecognizer.create_from_options(opts) as detector:
            while True:
                ok,frame=cap.read()
                if not ok: break
                frame=cv2.flip(frame,1)
                h,w=frame.shape[:2]
                now=time.monotonic()
                gap=previous is not None and now-previous>.4
                previous=now
                stamp=max(stamp+1,int(now*1000))
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                result=detector.recognize_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),stamp)
                gesture,label,score="NO HAND","None",0.
                if len(result.hand_landmarks)==1 and not gap:
                    p=np.array([(q.x*w,q.y*h) for q in result.hand_landmarks[0]])
                    world=np.array([(q.x,q.y,q.z) for q in result.hand_world_landmarks[0]])
                    if result.gestures and result.gestures[0]:
                        cat=result.gestures[0][0]
                        label,score=cat.category_name,cat.score
                    gesture=interpret(p,world,label,score)
                    for a,b in EDGES:
                        cv2.line(frame,tuple(p[a].astype(int)),tuple(p[b].astype(int)),(0,220,0),2)
                    for q in p:
                        cv2.circle(frame,tuple(q.astype(int)),3,(0,255,255),-1)
                elif len(result.hand_landmarks)>1:
                    gesture="TWO HANDS"
                # Require a stable open palm before accepting commands after tracking loss.
                if gesture=="STOP":
                    pending=None
                    if neutral_since is None: neutral_since=now
                    if now-neutral_since>=.4:
                        armed=True
                        fired=False
                elif gesture == "NEUTRAL":
                    pending=neutral_since=None  # allow transitions without moving
                elif gesture not in ("LEFT","RIGHT","UP","DOWN","GRIP"):
                    armed=False
                    pending=neutral_since=None
                    fired=False
                elif armed and not grip:
                    neutral_since=None
                    if pending != gesture:
                        pending,since=gesture,now
                    if now-since>=DWELL and not fired:
                        command=None
                        if gesture in ("LEFT","RIGHT"):
                            if now-last_step>=REPEAT:
                                delta=-1 if gesture=="LEFT" else 1
                                if 30<=rotation+delta<=120:
                                    rotation+=delta
                                    command="R "+str(delta)
                                last_step=now
                        elif gesture in ("UP","DOWN"):
                            if lift != gesture:
                                lift=gesture
                                command="LIFT_"+lift
                            fired=True
                        elif gesture=="GRIP":
                            grip=True
                            command="START_GRIP"
                            fired=True
                        if command:
                            last=command
                            print("WOULD SEND:",command,flush=True)
                else:
                    pending=neutral_since=None
                cv2.rectangle(frame,(0,0),(w,145),(25,25,25),-1)
                lines=[f"Gesture: {gesture} | Model: {label} {score:.2f}",
                       f"Rotation: {rotation} | Lift: {lift} | Last: {last}",
                       f"Armed: {armed} | Grip latched: {grip}",
                       "Peace: up | Thumb down: down | Palm: rearm",
                       "SIMULATION ONLY"]
                for i,line in enumerate(lines):
                    cv2.putText(frame,line,(8,23+i*27),cv2.FONT_HERSHEY_SIMPLEX,.49,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow("BE5700 Hand Gesture Test",frame)
                key=cv2.waitKey(1)&255
                if key in (ord("q"),27): break
                if key==ord("c"):
                    grip=False
                    armed=False
                    pending=neutral_since=None
                    fired=False
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__=="__main__":
    main()
