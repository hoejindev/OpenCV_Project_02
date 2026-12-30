# 컴퓨터와 가위바위보: 스페이스를 누르면 3, 2, 1 카운트다운 뒤에 내 손 모양과 컴퓨터를 비교한다.
#   Space: 판 시작 (카운트다운 중에는 무시)   r: 점수 0으로   q: 끝내기
#
# 손 모양 읽기는 d6_shape.py와 같다. (이 파일만으로 돌아가도록 그대로 옮겨 두었다)
#
# 손 관절 21개 번호
#   0 손목
#   엄지 1 2 3 4(끝)   검지 5(뿌리) 6(가운데 마디) 7 8(끝)   중지 9 10 11 12
#   약지 13 14 15 16   소지 17 18 19 20
#
# 손의 위치·거리·방향, 왼손·오른손이 바뀌어도 같은 결과가 나오도록
# 좌표 값(위/아래, 왼쪽/오른쪽)을 직접 비교하지 않고 관절 사이의 "거리"만 비교한다.

import os
import random
import time
from collections import Counter, deque

import cv2
import mediapipe as mp
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")

WINDOW_NAME = "Game"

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
RED = (0, 0, 255)
BLACK = (0, 0, 0)

# 게임
CHOICES = [ROCK, SCISSORS, PAPER]
BEATS = {ROCK: SCISSORS, SCISSORS: PAPER, PAPER: ROCK}     # 왼쪽이 오른쪽을 이긴다
COUNTDOWN_SECONDS = 3
WIN = "WIN"
LOSE = "LOSE"
DRAW = "DRAW"
INVALID = "INVALID"
OUTCOME_COLORS = {WIN: GREEN, LOSE: RED, DRAW: WHITE, INVALID: GRAY}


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


def put_text(image, text, org, font, scale, color, thickness):
    """글자를 검은 외곽선과 함께 쓴다. 배경이 밝거나 복잡해도 글자가 잘 보인다.
    같은 글자를 먼저 검은색으로 더 굵게 쓰고, 그 위에 원래 색으로 덮어 쓴다."""
    outline = thickness + max(2, thickness)          # 외곽선 두께: 글자가 굵을수록 같이 굵게
    cv2.putText(image, text, org, font, scale, BLACK, outline, cv2.LINE_AA)
    cv2.putText(image, text, org, font, scale, color, thickness, cv2.LINE_AA)


def draw_status(image, shape):
    """지금 읽은 손 모양 글자를 왼쪽 위에 그린다."""
    put_text(image, shape, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, YELLOW, 3)


class Game:
    """카운트다운, 컴퓨터의 선택, 판정, 점수를 맡는다. 시간(now)을 밖에서 받아서 카메라 없이도 시험할 수 있다."""

    def __init__(self):
        self.counting = False       # 카운트다운 중인지
        self.start_time = 0.0
        self.computer = None        # 이번 판 컴퓨터의 선택 (카운트다운이 끝나기 전에는 화면에 안 보임)
        self.last = None            # 지난 판 결과: (내가 낸 것, 컴퓨터가 낸 것, 결과)
        self.score = {WIN: 0, LOSE: 0, DRAW: 0}

    def start(self, now):
        """스페이스: 새 판 시작. 카운트다운 중이면 무시해서 처음부터 다시 시작되지 않게 한다."""
        if self.counting:
            return
        self.counting = True
        self.start_time = now
        self.computer = random.choice(CHOICES)     # 판마다 무작위
        self.last = None                           # 지난 판 결과는 새 판을 시작할 때 지운다

    def countdown_number(self, now):
        """지금 보여 줄 숫자 3, 2, 1. 카운트다운 중이 아니면 None."""
        if not self.counting:
            return None
        return COUNTDOWN_SECONDS - int(now - self.start_time)

    def update(self, now, player):
        """매 프레임 부른다. 카운트다운이 끝나는 순간의 손 모양(player)으로 판정한다."""
        if not self.counting or now - self.start_time < COUNTDOWN_SECONDS:
            return
        self.counting = False
        if player not in CHOICES:               # 손이 없거나 UNKNOWN
            outcome = INVALID                   # 점수는 바꾸지 않는다
        elif player == self.computer:
            outcome = DRAW
        elif BEATS[player] == self.computer:
            outcome = WIN
        else:
            outcome = LOSE
        if outcome != INVALID:
            self.score[outcome] += 1
        self.last = (player, self.computer, outcome)

    def reset_score(self):
        """r: 이긴, 진, 비긴 횟수를 모두 0으로"""
        self.score = {WIN: 0, LOSE: 0, DRAW: 0}


def put_center(image, text, y, scale, color, thickness):
    """글자를 가로 가운데에 쓴다."""
    (text_width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = (image.shape[1] - text_width) // 2
    put_text(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def draw_game(image, game, now):
    """카운트다운 숫자, 지난 판 결과, 점수, 안내 글자를 그린다."""
    height = image.shape[0]

    number = game.countdown_number(now)
    if number is not None:
        put_center(image, str(number), height // 2 + 40, 5, YELLOW, 10)
    elif game.last is not None:
        player, computer, outcome = game.last
        # 지난 판 결과는 왼쪽 위, 지금 손 모양 글자 아래에 쓴다.
        put_text(image, f"YOU {player}  vs  CPU {computer}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)
        put_text(image, outcome, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 2.0, OUTCOME_COLORS[outcome], 5)

    score = game.score
    put_text(image, f"WIN {score[WIN]}   LOSE {score[LOSE]}   DRAW {score[DRAW]}",
                (10, height - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)
    put_text(image, "SPACE: play   r: reset   q: quit",
                (10, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)


def main():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("웹캠을 열지 못했습니다.")
        raise SystemExit(1)

    hand_landmarker = create_hand_landmarker()
    smoother = Smoother()
    game = Game()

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

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                points = np.array([(lm.x * frame_width, lm.y * frame_height) for lm in hand])
                shape = smoother.update(classify(read_fingers(points)))
                for x, y in points.astype(int):
                    cv2.circle(frame_bgr, (int(x), int(y)), 3, GREEN, -1)
            else:
                shape = smoother.update(NO_HAND)

            # 카운트다운이 끝나는 순간이면 지금 보이는 손 모양으로 판정한다.
            now = time.monotonic()
            game.update(now, shape)

            draw_status(frame_bgr, shape)
            draw_game(frame_bgr, game, now)
            cv2.imshow(WINDOW_NAME, frame_bgr)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                game.start(time.monotonic())
            elif key == ord("r"):
                game.reset_score()
    finally:
        camera.release()
        hand_landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
