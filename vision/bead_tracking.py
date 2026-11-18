
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime

# Camera settings
camera_id = 1  # Use the same ID as camera_test.py
cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("Camera not found")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Detect colored beads (pink, green, orange, red, etc.) across all hues.
# Clear/neutral areas usually have low saturation. Lower min_saturation
# for faint beads, or raise it if the background is being detected.
min_saturation = 20
min_brightness = 40
min_bead_area = 200  # Pixels squared; allow smaller beads.
upper_color = np.array([179, 255, 255])

mask_window = "Colored Bead Mask"
cv2.namedWindow(mask_window)
cv2.createTrackbar("Min saturation", mask_window, min_saturation, 255,
                   lambda value: None)

baseline_width = None

output_dir = Path(__file__).resolve().parent / "captures"
output_dir.mkdir(exist_ok=True)

print("B = Set baseline | S = Save image | Q = Quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera read failed")
        break

    # Keep saturated colors while rejecting clear/neutral and dark areas.
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    min_saturation = cv2.getTrackbarPos("Min saturation", mask_window)
    lower_color = np.array([0, min_saturation, min_brightness])
    mask = cv2.inRange(hsv, lower_color, upper_color)

    # Remove small noise and fill gaps
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Find bead outline
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:
        bead = max(contours, key=cv2.contourArea)

        if cv2.contourArea(bead) > min_bead_area:
            x, y, w, h = cv2.boundingRect(bead)

            # Draw outline and bounding box
            cv2.drawContours(frame, [bead], -1, (0, 255, 0), 2)
            cv2.rectangle(frame, (x, y), (x+w, y+h),
                          (255, 0, 0), 2)

            cv2.putText(
                frame, f"Width: {w}px  Height: {h}px",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2
            )

            # Compare current width with baseline
            if baseline_width is not None:
                deformation = (
                    (baseline_width - w) / baseline_width
                ) * 100

                cv2.putText(
                    frame, f"Width change: {deformation:.1f}%",
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 255), 2
                )

    # Display live image and segmentation mask
    cv2.imshow("BE5700 Bead Tracking", frame)
    cv2.imshow(mask_window, mask)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("b") and contours:
        bead = max(contours, key=cv2.contourArea)
        if cv2.contourArea(bead) > min_bead_area:
            _, _, baseline_width, _ = cv2.boundingRect(bead)
            print(f"Baseline width: {baseline_width}px")

    elif key == ord("s"):
        filename = output_dir / (
            f"bead_{datetime.now():%Y%m%d_%H%M%S}.png"
        )
        cv2.imwrite(str(filename), frame)
        print(f"Saved {filename}")

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
