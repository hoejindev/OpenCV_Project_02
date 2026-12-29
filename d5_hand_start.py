import time

import cv2
import mediapipe as mp

MODEL_PATH = "hand_landmarker.task"

# 1. 처음 한 번: 손 관절을 찾는 탐지기를 만든다.
hand_options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1,
)
hand_landmarker = mp.tasks.vision.HandLandmarker.create_from_options(hand_options)

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("웹캠을 열지 못했습니다.")
    raise SystemExit

start_time = time.monotonic()
last_timestamp_ms = -1

while True:
    ok, frame_bgr = camera.read()
    if not ok:
        break

    # 2. 프레임마다: 프레임을 탐지기에 넘겨 결과를 받는다.
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    timestamp_ms = int((time.monotonic() - start_time) * 1000)
    if timestamp_ms <= last_timestamp_ms:
        timestamp_ms = last_timestamp_ms + 1
    last_timestamp_ms = timestamp_ms
    result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)

    # 3. result.hand_landmarks 는 찾은 손의 목록이다.
    #    손 하나는 관절 21개의 목록이고, 관절 하나에는 x, y 가 들어 있다.
    frame_height, frame_width = frame_bgr.shape[:2]
    for hand_landmarks in result.hand_landmarks:
        for landmark in hand_landmarks:
            point_x = int(landmark.x * frame_width)
            point_y = int(landmark.y * frame_height)
            cv2.circle(frame_bgr, (point_x, point_y), 5, (0, 255, 0), -1)

    cv2.imshow("Hand", frame_bgr)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
hand_landmarker.close()
cv2.destroyAllWindows()