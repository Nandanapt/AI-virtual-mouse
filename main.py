import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import math
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Screen size
screen_w, screen_h = pyautogui.size()

# Load hand model
base_options = python.BaseOptions(model_asset_path=r"C:\Users\nanda\Downloads\hand_landmarker.task")

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = detector.detect(mp_image)

    if result.hand_landmarks:
        for hand in result.hand_landmarks:

            # Index finger tip
            x1 = int(hand[8].x * w)
            y1 = int(hand[8].y * h)

            # Thumb tip
            x2 = int(hand[4].x * w)
            y2 = int(hand[4].y * h)

            cv2.circle(frame,(x1,y1),10,(0,255,0),-1)

            # Move mouse
            screen_x = screen_w * x1 / w
            screen_y = screen_h * y1 / h
            pyautogui.moveTo(screen_x,screen_y)

            # Click gesture
            distance = math.hypot(x2-x1,y2-y1)

            if distance < 40:
                pyautogui.click()

    cv2.imshow("Virtual Mouse",frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()