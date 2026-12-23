import os
import time

# 웹캠 영상 보여 주기는 d2_camera.py의 run을 그대로 쓴다.
# d2_camera가 OpenCV 로그 끄기를 설정하므로 cv2보다 먼저 import한다.
from d2_camera import run

import cv2
from ultralytics import YOLO

WINDOW_NAME = "Watch"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "yolov8n.pt")

CONF_START = 0.50       # 시작할 때의 신뢰도 기준값
CONF_STEP = 0.05        # u/d 한 번에 바뀌는 양
CONF_MIN = 0.05
CONF_MAX = 0.95

BLUE = (255, 0, 0)      # OpenCV 색은 BGR 순서
RED = (0, 0, 255)
GREEN = (0, 255, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX

if not os.path.exists(MODEL_PATH):
    print(f"물체 검출 모델 파일이 없습니다: {MODEL_PATH}")
    raise SystemExit(1)

model = YOLO(MODEL_PATH)

# 프로그램이 도는 동안 바뀌는 값들
state = {
    "conf": CONF_START,
    "fps": 0.0,                     # 화면에 적는 FPS (약 1초마다 바뀜)
    "fps_count": 0,                 # 지금 재는 1초 동안 보여 준 프레임 수
    "fps_start": time.monotonic(),  # 지금 재는 1초가 시작된 시각
}


def update_fps():
    """프레임 하나를 보여 줄 때마다 부른다. 1초가 지나면 FPS를 새로 계산한다."""
    state["fps_count"] += 1
    elapsed = time.monotonic() - state["fps_start"]
    if elapsed >= 1.0:
        state["fps"] = state["fps_count"] / elapsed
        state["fps_count"] = 0
        state["fps_start"] = time.monotonic()


def draw_watch(frame):
    """물체 네모·이름·신뢰도, 물체 수, FPS, 기준값, 휴대전화 경고를 그린다."""
    update_fps()

    # conf=기준값: 기준보다 낮은 탐지는 여기서 이미 빠지므로
    # 네모, Objects 수, PHONE! 경고 모두에서 빠진다.
    # verbose=False: 프레임마다 터미널에 검출 결과를 출력하지 않는다
    result = model.predict(frame, conf=state["conf"], verbose=False)[0]
    boxes = result.boxes

    phone_found = False
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].int().tolist()
        name = model.names[int(box.cls[0])]
        score = float(box.conf[0])
        color = BLUE if name == "person" else RED
        if name == "cell phone":
            phone_found = True

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text_y = max(y1 - 8, 20)   # 물체가 화면 위쪽 끝에 있어도 글자가 보이게
        cv2.putText(frame, f"{name} {score:.2f}", (x1, text_y), FONT, 0.6, color, 2)

    cv2.putText(frame, f"Objects {len(boxes)}", (10, 30), FONT, 1.0, GREEN, 2)
    cv2.putText(frame, f"FPS {state['fps']:.1f}", (10, 65), FONT, 1.0, GREEN, 2)
    cv2.putText(frame, f"Conf {state['conf']:.2f}", (10, 100), FONT, 1.0, GREEN, 2)

    if phone_found:
        # 화면 위쪽 가운데에 큰 글자로 한 번만 적는다
        text = "PHONE!"
        (tw, th), _ = cv2.getTextSize(text, FONT, 2.0, 5)
        x = (frame.shape[1] - tw) // 2
        cv2.putText(frame, text, (x, th + 20), FONT, 2.0, RED, 5)


def next_shot_path():
    """아직 없는 shot_001.jpg, shot_002.jpg, ... 중 첫 번째 경로를 돌려준다."""
    n = 1
    while True:
        path = os.path.join(BASE_DIR, f"shot_{n:03d}.jpg")
        if not os.path.exists(path):
            return path
        n += 1


def handle_key(key, frame):
    if key == ord(" "):
        path = next_shot_path()
        cv2.imwrite(path, frame)   # frame에는 네모와 글자가 이미 그려져 있다
        print(f"저장했습니다: {os.path.basename(path)}")
    elif key == ord("u"):
        state["conf"] = min(round(state["conf"] + CONF_STEP, 2), CONF_MAX)
    elif key == ord("d"):
        state["conf"] = max(round(state["conf"] - CONF_STEP, 2), CONF_MIN)


if __name__ == "__main__":
    run(WINDOW_NAME, draw_watch, on_key=handle_key)
