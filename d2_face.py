import os

# 웹캠 영상 보여 주기는 d2_camera.py의 run을 그대로 쓴다.
# d2_camera가 OpenCV 로그 끄기를 설정하므로 cv2보다 먼저 import한다.
from d2_camera import run

import cv2

WINDOW_NAME = "Face"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "face_detection_yunet_2023mar.onnx")
SCORE_THRESHOLD = 0.7   # 이 값보다 신뢰도가 낮은 얼굴은 버린다

GREEN = (0, 255, 0)     # OpenCV 색은 BGR 순서
YELLOW = (0, 255, 255)

if not os.path.exists(MODEL_PATH):
    print(f"얼굴 검출 모델 파일이 없습니다: {MODEL_PATH}")
    raise SystemExit(1)

# 입력 크기는 프레임마다 setInputSize로 맞춘다
detector = cv2.FaceDetectorYN.create(MODEL_PATH, "", (320, 320), SCORE_THRESHOLD)


def draw_faces(frame):
    """frame에서 얼굴을 찾아 네모와 신뢰도, 왼쪽 위에 얼굴 수를 그린다."""
    h, w = frame.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(frame)   # 얼굴이 없으면 None
    if faces is None:
        faces = []

    # 가장 큰 얼굴(가로 x 세로 넓이 기준)의 번호
    largest = max(range(len(faces)),
                  key=lambda i: faces[i][2] * faces[i][3],
                  default=-1)

    for i, face in enumerate(faces):
        x, y, fw, fh = face[:4].astype(int)
        score = face[14]
        color = YELLOW if i == largest else GREEN

        cv2.rectangle(frame, (x, y), (x + fw, y + fh), color, 2)
        text_y = max(y - 8, 20)   # 얼굴이 화면 위쪽 끝에 있어도 글자가 보이게
        cv2.putText(frame, f"FACE {score:.2f}", (x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.putText(frame, f"Faces {len(faces)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, GREEN, 2)


if __name__ == "__main__":
    run(WINDOW_NAME, draw_faces)
