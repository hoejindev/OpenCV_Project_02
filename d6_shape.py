# 가위바위보 읽기: 웹캠에 낸 손 모양을 ROCK, SCISSORS, PAPER, UNKNOWN 가운데 하나로 읽어 표시한다.
#   q: 끝내기
#
# 손 관절 21개 번호
#   0 손목
#   엄지 1 2 3 4(끝)   검지 5(뿌리) 6(가운데 마디) 7 8(끝)   중지 9 10 11 12
#   약지 13 14 15 16   소지 17 18 19 20
#
# 손의 위치·거리·방향, 왼손·오른손이 바뀌어도 같은 결과가 나오도록
# 좌표 값(위/아래, 왼쪽/오른쪽)을 직접 비교하지 않고 관절 사이의 "거리"만 비교한다.
#   - 거리는 손을 옮기거나 돌리거나 좌우로 뒤집어도(왼손) 변하지 않는다.
#   - 손이 멀어져 작아지는 것은 손바닥 크기로 나눠서 없앤다.

import os
import time
from collections import Counter, deque

import cv2
import mediapipe as mp
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")

WINDOW_NAME = "Shape"

WRIST = 0
THUMB_TIP = 4
MIDDLE_MCP = 9          # 중지 뿌리 (손바닥 가운데쯤)

# 엄지를 뺀 네 손가락: (이름, 끝 관절, 가운데 마디)
FINGERS = [
    ("INDEX", 8, 6),
    ("MIDDLE", 12, 10),
    ("RING", 16, 14),
    ("PINKY", 20, 18),
]
FINGER_NAMES = ["THUMB", "INDEX", "MIDDLE", "RING", "PINKY"]   # 화면 표시 순서 (엄지부터 새끼까지)

# 엄지 끝이 손바닥 가운데(9번)에서 손바닥 크기의 이 배율보다 멀면 편 것으로 본다.
#   편 엄지: 약 0.7~1.0배   접어서 손바닥에 붙인 엄지: 약 0.2~0.4배
THUMB_OPEN_RATIO = 0.5

ROCK = "ROCK"
SCISSORS = "SCISSORS"
PAPER = "PAPER"
UNKNOWN = "UNKNOWN"
NO_HAND = "NO HAND"

# 최근 VOTE_FRAMES 프레임 중 절반이 넘는 프레임이 같은 모양이어야 글자를 바꾼다.
#   30fps에서 10프레임 = 약 0.33초. 모양을 바꾸면 6프레임(약 0.2초) 뒤에 따라 바뀐다.
#   손을 바꾸는 도중의 한두 프레임 오판은 표가 모자라 무시된다.
VOTE_FRAMES = 10

WHITE = (255, 255, 255)
GREEN = (0, 220, 0)
GRAY = (130, 130, 130)
YELLOW = (0, 255, 255)


def create_hand_landmarker():
    """손 관절을 찾는 탐지기를 만든다. (처음 한 번)"""
    hand_options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(hand_options)


def distance(points, a, b):
    """관절 a와 b 사이의 거리"""
    return float(np.linalg.norm(points[a] - points[b]))


def read_fingers(points):
    """다섯 손가락이 펴졌는지를 엄지부터 새끼 순서로 [True/False, ...] 5개로 돌려준다."""
    palm_size = distance(points, WRIST, MIDDLE_MCP)      # 손목~중지 뿌리: 손이 멀어지면 같이 작아진다

    # 엄지: 옆으로 접히는 손가락이라 다른 손가락과 같은 방법이 맞지 않는다.
    #       엄지 끝이 손바닥 가운데에서 충분히 떨어져 있으면 편 것이다.
    thumb_open = distance(points, THUMB_TIP, MIDDLE_MCP) > THUMB_OPEN_RATIO * palm_size

    # 나머지 네 손가락: 끝이 가운데 마디보다 손목에서 더 멀면 편 것이다.
    #                   접으면 끝이 손바닥 쪽으로 말려 들어와 손목에 더 가까워진다.
    others = [distance(points, WRIST, tip) > distance(points, WRIST, pip) for _, tip, pip in FINGERS]
    return [thumb_open] + others


def classify(fingers):
    """다섯 손가락 상태로 가위바위보를 정한다."""
    thumb, index, middle, ring, pinky = fingers
    four = (index, middle, ring, pinky)

    # 바위: 네 손가락을 모두 접음. 엄지는 주먹 옆에 붙든 감싸든 상관없이 보지 않는다.
    if not any(four):
        return ROCK
    # 보: 네 손가락을 모두 폄. 엄지가 살짝 덜 펴져도 보로 본다.
    if all(four):
        return PAPER
    # 가위 1: 검지와 중지를 폄 (약지, 소지는 접음)
    if index and middle and not ring and not pinky:
        return SCISSORS
    # 가위 2: 엄지와 검지를 폄 (중지, 약지, 소지는 접음)
    if thumb and index and not middle and not ring and not pinky:
        return SCISSORS
    return UNKNOWN


class Smoother:
    """최근 몇 프레임의 결과로 투표해서, 한두 프레임 튀는 결과에 글자가 깜빡이지 않게 한다."""

    def __init__(self, size=VOTE_FRAMES):
        self.recent = deque(maxlen=size)
        self.shown = NO_HAND

    def update(self, label):
        self.recent.append(label)
        best, votes = Counter(self.recent).most_common(1)[0]
        if votes > self.recent.maxlen // 2:      # 절반이 넘어야 바꾼다
            self.shown = best
        return self.shown


def draw_status(image, shape, fingers):
    """손 모양 글자와 다섯 손가락 상태를 그린다."""
    cv2.putText(image, shape, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, YELLOW, 4)

    # 펴진 손가락은 초록 글자, 접힌 손가락은 회색 글자로 엄지부터 새끼까지 늘어놓는다.
    x = 10
    for name, is_open in zip(FINGER_NAMES, fingers or [False] * 5):
        text = f"{name} {'O' if is_open else 'X'}"
        color = GREEN if (fingers and is_open) else GRAY
        cv2.putText(image, text, (x, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        (text_width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        x += text_width + 15


def main():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("웹캠을 열지 못했습니다.")
        raise SystemExit(1)

    hand_landmarker = create_hand_landmarker()
    smoother = Smoother()

    start_time = time.monotonic()
    last_timestamp_ms = -1

    try:
        while True:
            ok, frame_bgr = camera.read()
            if not ok:
                print("웹캠에서 프레임을 읽지 못했습니다.")
                break

            # 거울처럼 좌우를 뒤집는다. 탐지도 뒤집은 화면에서 해야 좌표가 화면과 맞는다.
            frame_bgr = cv2.flip(frame_bgr, 1)
            frame_height, frame_width = frame_bgr.shape[:2]

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            timestamp_ms = int((time.monotonic() - start_time) * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms
            result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)

            fingers = None
            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                points = np.array([(lm.x * frame_width, lm.y * frame_height) for lm in hand])
                fingers = read_fingers(points)
                shape = smoother.update(classify(fingers))
                for x, y in points.astype(int):
                    cv2.circle(frame_bgr, (int(x), int(y)), 3, GREEN, -1)
            else:
                shape = smoother.update(NO_HAND)

            draw_status(frame_bgr, shape, fingers)
            cv2.imshow(WINDOW_NAME, frame_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        hand_landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
