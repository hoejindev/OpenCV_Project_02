# 검지 끝 따라 그리기 (영상 + JSON 버전)
#   웹캠과 MediaPipe 대신, 영상 d5_hand.mp4와 프레임마다 손 관절 좌표를 담은 d5_hand.json을 쓴다.
#   검지만 편 동안 검지 끝이 지나간 자리를 빨간 선으로 잇는다.
#   c: 선 모두 지우기   q: 끝내기
#
# d5_hand.json의 모양: [프레임0, 프레임1, ...]
#   프레임 = 찾은 손의 목록 (손이 없으면 [])
#   손     = 관절 21개의 [x, y] 목록. x, y는 원본(뒤집기 전) 영상 기준 0~1 비율
# 손 관절 번호: 0 손목, 8 검지 끝, 12 중지 끝, 16 약지 끝, 20 소지 끝 (6, 10, 14, 18은 가운데 마디)

import json
import os

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_PATH = os.path.join(BASE_DIR, "d5_hand.mp4")
JSON_PATH = os.path.join(BASE_DIR, "d5_hand.json")

WINDOW_NAME = "Draw"

WRIST = 0
INDEX_TIP = 8
FINGERS = {             # 손가락마다 (끝 관절, 가운데 마디)
    "index": (8, 6),
    "middle": (12, 10),
    "ring": (16, 14),
    "pinky": (20, 18),
}

GREEN = (0, 255, 0)     # OpenCV 색은 BGR 순서
RED = (0, 0, 255)
LINE_THICKNESS = 5
TIP_RADIUS = 8


def mirror_points(hand, frame_width, frame_height):
    """원본 기준 비율 좌표(21개)를 거울 화면의 픽셀 좌표 배열(21 x 2)로 바꾼다.
    화면을 좌우로 뒤집었으므로 x는 1 - x가 된다."""
    return np.array([((1 - x) * frame_width, y * frame_height) for x, y in hand])


def is_finger_open(points, finger):
    """손가락 끝이 가운데 마디보다 손목에서 더 멀면 편 것으로 본다. (손을 기울여도 맞게 거리로 비교)"""
    tip, middle_joint = FINGERS[finger]
    wrist = points[WRIST]
    return np.linalg.norm(points[tip] - wrist) > np.linalg.norm(points[middle_joint] - wrist)


def only_index_open(points):
    """검지만 펴고 중지, 약지, 소지는 접었는지. (엄지는 보지 않는다)"""
    return (is_finger_open(points, "index")
            and not is_finger_open(points, "middle")
            and not is_finger_open(points, "ring")
            and not is_finger_open(points, "pinky"))


def main():
    with open(JSON_PATH) as hand_file:
        hands_by_frame = json.load(hand_file)

    capture = cv2.VideoCapture(VIDEO_PATH)
    if not capture.isOpened():
        print(f"영상을 열지 못했습니다: {VIDEO_PATH}")
        raise SystemExit(1)

    # 영상의 원래 속도대로 보여 주려고 한 프레임을 띄울 시간(ms)을 구한다.
    fps = capture.get(cv2.CAP_PROP_FPS)
    delay = int(1000 / fps) if fps > 0 else 33

    canvas = None               # 선만 그려 두는 검은 도화지. 영상과 따로 두어야 선이 끝까지 남는다.
    previous_point = None       # 바로 전 프레임에 그리던 검지 끝 위치. 그리던 중이 아니면 None.
    frame_index = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:                      # 영상이 끝남
                break

            # 1) 거울 화면
            frame = cv2.flip(frame, 1)
            frame_height, frame_width = frame.shape[:2]
            if canvas is None:
                canvas = np.zeros_like(frame)

            # 이 프레임의 손 목록 (JSON이 영상보다 짧으면 손이 없는 것으로 본다)
            hands = hands_by_frame[frame_index] if frame_index < len(hands_by_frame) else []
            frame_index += 1

            tip = None
            drawing = False
            if hands:
                points = mirror_points(hands[0], frame_width, frame_height)
                tip = tuple(int(v) for v in points[INDEX_TIP])
                drawing = only_index_open(points)

            # 3) 검지만 편 프레임이 이어지는 동안 바로 전 위치와 선으로 잇는다.
            # 4), 5) 손이 없거나 검지·중지를 편 프레임이면 previous_point를 None으로 끊는다.
            #        그래서 다시 검지만 펴면 끊긴 곳과 잇지 않고 새 선이 시작된다.
            if drawing:
                if previous_point is not None:
                    cv2.line(canvas, previous_point, tip, RED, LINE_THICKNESS, cv2.LINE_AA)
                previous_point = tip
            else:
                previous_point = None

            # 화면 = 거울 영상 + 선 + 검지 끝 초록 원
            display = frame.copy()
            line_mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY) > 0
            display[line_mask] = canvas[line_mask]
            if tip is not None:             # 2) 손이 있는 프레임에서만
                cv2.circle(display, tip, TIP_RADIUS, GREEN, cv2.FILLED, cv2.LINE_AA)

            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(delay) & 0xFF
            if key == ord("q"):             # 7)
                break
            elif key == ord("c"):           # 6)
                canvas[:] = 0
                previous_point = None
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
