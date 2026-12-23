import os

# 웹캠 영상 보여 주기는 d2_camera.py의 run을 그대로 쓴다.
# d2_camera가 OpenCV 로그 끄기를 설정하므로 cv2보다 먼저 import한다.
from d2_camera import run

import cv2
from ultralytics import YOLO

WINDOW_NAME = "Object"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolov8n.pt")
CONF_THRESHOLD = 0.5    # 이 값보다 신뢰도가 낮은 물체는 버린다

BLUE = (255, 0, 0)      # OpenCV 색은 BGR 순서
RED = (0, 0, 255)
GREEN = (0, 255, 0)

if not os.path.exists(MODEL_PATH):
    print(f"물체 검출 모델 파일이 없습니다: {MODEL_PATH}")
    raise SystemExit(1)

model = YOLO(MODEL_PATH)


def draw_objects(frame):
    """frame에서 물체를 찾아 네모와 이름·신뢰도, 왼쪽 위에 물체 수를 그린다."""
    # verbose=False: 프레임마다 터미널에 검출 결과를 출력하지 않는다
    result = model.predict(frame, conf=CONF_THRESHOLD, verbose=False)[0]
    boxes = result.boxes

    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].int().tolist()
        name = model.names[int(box.cls[0])]
        score = float(box.conf[0])
        color = BLUE if name == "person" else RED

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text_y = max(y1 - 8, 20)   # 물체가 화면 위쪽 끝에 있어도 글자가 보이게
        cv2.putText(frame, f"{name} {score:.2f}", (x1, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.putText(frame, f"Objects {len(boxes)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, GREEN, 2)


if __name__ == "__main__":
    run(WINDOW_NAME, draw_objects)
