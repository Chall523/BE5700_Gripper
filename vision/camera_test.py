
import cv2

# Open USB camera
camera_id = 1

cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera not found. Try camera_id = 1")
    exit()

# Set camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Press S to save an image, Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Could not read camera")
        break

    cv2.imshow("BE5700 Arducam", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        cv2.imwrite("bead_test.png", frame)
        print("Image saved")

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
