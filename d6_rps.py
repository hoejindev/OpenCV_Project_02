# 가위바위보 (영상 + JSON 버전)
#   웹캠과 MediaPipe 대신, 영상 d6_hand.mp4와 프레임마다 손 관절 좌표를 담은 d6_hand.json을 쓴다.
#   컴퓨터가 낼 것은 d6_computer.json에 판 순서대로 들어 있다.
#   Space: 지금 프레임의 손 모양으로 한 판 하기   q: 끝내기
#
# 화면 (모두 속을 채운 네모, 글자 없음)
#   모양 상자 (20,20)~(120,80)   : 지금 프레임의 손 모양 색. 손이 없으면 그리지 않는다.
#   결과 상자 (520,20)~(620,80)  : 지난 판 결과 색. 한 판도 안 했으면 그리지 않는다.
#   아래쪽 네모                   : 이긴 판 수만큼 초록(y 400~430), 진 판 수만큼 빨강(y 440~470)
#
# d6_hand.json의 모양: [프레임0, 프레임1, ...], 프레임 = 손 목록(없으면 []), 손 = 관절 21개의 [x, y] (0~1 비율)
# 손 관절 번호: 0 손목, 4 엄지 끝, 9 중지 뿌리, 8/12/16/20 검지·중지·약지·소지 끝, 6/10/14/18 각 가운데 마디

import json
import os

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_PATH = os.path.join(BASE_DIR, "d6_hand.mp4")
HAND_PATH = os.path.join(BASE_DIR, "d6_hand.json")
COMPUTER_PATH = os.path.join(BASE_DIR, "d6_computer.json")

WINDOW_NAME = "Game"

ROCK = "ROCK"
SCISSORS = "SCISSORS"
PAPER = "PAPER"
UNKNOWN = "UNKNOWN"
CHOICES = (ROCK, SCISSORS, PAPER)
BEATS = {ROCK: SCISSORS, SCISSORS: PAPER, PAPER: ROCK}     # 왼쪽이 오른쪽을 이긴다

WIN = "WIN"
LOSE = "LOSE"
DRAW = "DRAW"
INVALID = "INVALID"

# 색 (OpenCV는 BGR 순서)
SHAPE_COLORS = {
    ROCK: (0, 0, 255),          # 빨강
    SCISSORS: (0, 255, 0),      # 초록
    PAPER: (255, 0, 0),         # 파랑
    UNKNOWN: (0, 255, 255),     # 노랑 (셋 중 어느 것도 아닌 모양)
}
RESULT_COLORS = {
    LOSE: (0, 0, 255),          # 빨강
    WIN: (0, 255, 0),           # 초록
    DRAW: (255, 0, 0),          # 파랑
    INVALID: (0, 255, 255),     # 노랑
}
WIN_BOX_COLOR = (0, 255, 0)     # 이긴 판 네모: 초록
LOSE_BOX_COLOR = (0, 0, 255)    # 진 판 네모: 빨강

SHAPE_BOX = ((20, 20), (120, 80))
RESULT_BOX = ((520, 20), (620, 80))

# 손가락 판정 (d6_shape.py와 같은 방법: 관절 사이 거리만 비교해서 위치·크기·방향·왼손/오른손에 상관없다)
WRIST = 0
THUMB_TIP = 4
MIDDLE_MCP = 9
FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]   # 검지, 중지, 약지, 소지의 (끝, 가운데 마디)
THUMB_OPEN_RATIO = 0.5


def distance(points, a, b):
    return float(np.linalg.norm(points[a] - points[b]))


def read_fingers(points):
    """다섯 손가락이 펴졌는지를 엄지부터 새끼 순서로 돌려준다."""
    palm_size = distance(points, WRIST, MIDDLE_MCP)
    # 엄지: 끝이 손바닥 가운데(9번)에서 손바닥 크기의 절반보다 멀면 편 것
    thumb_open = distance(points, THUMB_TIP, MIDDLE_MCP) > THUMB_OPEN_RATIO * palm_size
    # 나머지: 끝이 가운데 마디보다 손목에서 더 멀면 편 것
    others = [distance(points, WRIST, tip) > distance(points, WRIST, pip) for tip, pip in FINGERS]
    return [thumb_open] + others


def classify(fingers):
    """다섯 손가락 상태로 ROCK, SCISSORS, PAPER, UNKNOWN을 정한다."""
    thumb, index, middle, ring, pinky = fingers
    four = (index, middle, ring, pinky)
    if not any(four):
        return ROCK                                     # 네 손가락 모두 접음 (엄지는 상관없음)
    if all(four):
        return PAPER                                    # 네 손가락 모두 폄
    if index and middle and not ring and not pinky:
        return SCISSORS                                 # 검지·중지 가위
    if thumb and index and not middle and not ring and not pinky:
        return SCISSORS                                 # 엄지·검지 가위
    return UNKNOWN


def shape_of(hands, frame_width, frame_height):
    """이 프레임의 손 모양. 손이 없으면 None.
    거리만 비교하는 판정이라 좌표를 좌우로 뒤집든 말든 결과가 같아서, JSON 좌표를 그대로 쓴다."""
    if not hands:
        return None
    points = np.array(hands[0]) * [frame_width, frame_height]
    return classify(read_fingers(points))


def judge(player, computer):
    """한 판의 결과. 손이 없거나(None) UNKNOWN이면 INVALID."""
    if player not in CHOICES:
        return INVALID
    if player == computer:
        return DRAW
    return WIN if BEATS[player] == computer else LOSE


class Game:
    """판 수, 컴퓨터 차례, 점수, 지난 판 결과를 맡는다."""

    def __init__(self, computer_shapes):
        self.computer_shapes = computer_shapes
        self.turn = 0               # 이번 판 컴퓨터 차례 (무효인 판에도 다음으로 넘어간다)
        self.last_result = None     # 한 판도 안 했으면 None
        self.wins = 0
        self.losses = 0

    def play(self, player):
        # 판이 목록보다 많아지면 처음부터 다시 돈다
        computer = self.computer_shapes[self.turn % len(self.computer_shapes)]
        self.turn += 1
        result = judge(player, computer)
        if result == WIN:
            self.wins += 1
        elif result == LOSE:
            self.losses += 1
        # DRAW, INVALID는 점수가 바뀌지 않는다
        self.last_result = result
        return computer, result


def draw_screen(image, shape, game):
    """모양 상자, 결과 상자, 이긴/진 판 네모를 그린다."""
    if shape is not None:
        cv2.rectangle(image, *SHAPE_BOX, SHAPE_COLORS[shape], cv2.FILLED)
    if game.last_result is not None:
        cv2.rectangle(image, *RESULT_BOX, RESULT_COLORS[game.last_result], cv2.FILLED)
    for n in range(game.wins):
        cv2.rectangle(image, (20 + 40 * n, 400), (50 + 40 * n, 430), WIN_BOX_COLOR, cv2.FILLED)
    for n in range(game.losses):
        cv2.rectangle(image, (20 + 40 * n, 440), (50 + 40 * n, 470), LOSE_BOX_COLOR, cv2.FILLED)


def main():
    with open(HAND_PATH) as hand_file:
        hands_by_frame = json.load(hand_file)
    with open(COMPUTER_PATH) as computer_file:
        computer_shapes = json.load(computer_file)

    capture = cv2.VideoCapture(VIDEO_PATH)
    if not capture.isOpened():
        print(f"영상을 열지 못했습니다: {VIDEO_PATH}")
        raise SystemExit(1)

    fps = capture.get(cv2.CAP_PROP_FPS)
    delay = int(1000 / fps) if fps > 0 else 33

    game = Game(computer_shapes)
    frame_index = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:                      # 영상이 끝남
                break

            frame = cv2.flip(frame, 1)      # 거울 화면
            frame_height, frame_width = frame.shape[:2]
            hands = hands_by_frame[frame_index] if frame_index < len(hands_by_frame) else []
            frame_index += 1

            shape = shape_of(hands, frame_width, frame_height)

            draw_screen(frame, shape, game)
            cv2.imshow(WINDOW_NAME, frame)

            # 지금 화면에 떠 있는 프레임을 보고 누른 키이므로, 이 프레임의 손 모양으로 판정한다.
            # 결과 상자와 네모는 다음 프레임부터 새 결과로 그려진다.
            key = cv2.waitKey(delay) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):             # 누른 프레임의 손 모양으로 바로 한 판
                computer, result = game.play(shape)
                print(f"YOU {shape}  CPU {computer}  -> {result}")
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
