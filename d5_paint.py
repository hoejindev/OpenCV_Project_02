# 손 모양 그림판: 키보드 없이 손 모양만으로 그리고, 옮기고, 색을 바꾸고, 지운다.
#   검지만 편다          → DRAW  : 검지 끝이 지나간 자리에 선을 그린다
#   검지와 중지를 편다   → MOVE  : 그리지 않고 옮겨 가기만 한다
#   주먹을 쥔다          → ERASE : 주먹이 지나간 자리를 지운다
#   화면 위쪽 색 상자에 검지 끝을 대면 색이 바뀌고, CLEAR 상자에 대면 모두 지워진다.
#   q: 끝내기 (창 닫기용으로만 키보드를 쓴다)
#
# 손 관절 21개 번호: 0 손목, 4 엄지 끝, 8 검지 끝, 12 중지 끝, 16 약지 끝, 20 소지 끝
#                   (6, 10, 14, 18은 각 손가락의 가운데 마디)

import os
import time

import cv2
import mediapipe as mp
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")

WINDOW_NAME = "Paint"

WRIST = 0
INDEX_TIP = 8
# 손가락마다 (끝 관절, 가운데 마디): 검지, 중지, 약지, 소지
FINGERS = {
    "index": (8, 6),
    "middle": (12, 10),
    "ring": (16, 14),
    "pinky": (20, 18),
}
PALM_POINTS = (0, 5, 9, 13, 17)     # 손바닥 가운데를 구할 때 쓰는 관절 (손목, 손가락 뿌리 4개)

# 손 모양 이름 (화면에 표시되는 글자)
DRAW = "DRAW"
MOVE = "MOVE"
ERASE = "ERASE"
OTHER = "OTHER"         # 세 가지 중 어디에도 안 맞는 손 모양
NO_HAND = "NO HAND"

STABLE_FRAMES = 3       # 같은 손 모양이 이 프레임 수만큼 이어져야 바뀐 것으로 본다 (글자가 깜빡이지 않게)

# 화면 위쪽 상자 줄
TOOLBAR_HEIGHT = 70
COLORS = [              # (이름, BGR 색)
    ("RED", (0, 0, 255)),
    ("YELLOW", (0, 255, 255)),
    ("GREEN", (0, 200, 0)),
    ("BLUE", (255, 80, 0)),
    ("PURPLE", (200, 0, 200)),
]
CLEAR = "CLEAR"

LINE_THICKNESS = 6
ERASER_RADIUS = 40
WHITE = (255, 255, 255)
GRAY = (60, 60, 60)


def create_hand_landmarker():
    """손 관절을 찾는 탐지기를 만든다. (처음 한 번)"""
    hand_options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(hand_options)


def to_pixels(hand, frame_width, frame_height):
    """관절 21개의 비율 좌표(0~1)를 화면 픽셀 좌표 배열(21 x 2)로 바꾼다."""
    return np.array([(lm.x * frame_width, lm.y * frame_height) for lm in hand])


def is_finger_open(points, finger):
    """손가락이 펴졌는지: 손가락 끝이 가운데 마디보다 손목에서 더 멀면 편 것으로 본다.
    y 좌표만 비교하면 손을 옆으로 기울였을 때 틀리므로, 손목에서의 거리로 비교한다."""
    tip, middle_joint = FINGERS[finger]
    wrist = points[WRIST]
    return np.linalg.norm(points[tip] - wrist) > np.linalg.norm(points[middle_joint] - wrist)


def read_gesture(points):
    """관절 좌표로 손 모양을 읽는다. 엄지는 보지 않는다."""
    index, middle, ring, pinky = (is_finger_open(points, f) for f in ("index", "middle", "ring", "pinky"))
    if index and not middle and not ring and not pinky:
        return DRAW
    if index and middle and not ring and not pinky:
        return MOVE
    if not index and not middle and not ring and not pinky:
        return ERASE
    return OTHER


def make_toolbar(frame_width):
    """화면 위쪽에 늘어놓을 상자 목록: [(이름, 색 또는 None, (x1, y1, x2, y2)), ...]"""
    items = COLORS + [(CLEAR, None)]
    box_width = frame_width // len(items)
    boxes = []
    for i, (name, color) in enumerate(items):
        x1 = i * box_width + 5
        x2 = (i + 1) * box_width - 5
        boxes.append((name, color, (x1, 5, x2, TOOLBAR_HEIGHT - 5)))
    return boxes


def box_at(boxes, point):
    """point가 들어 있는 상자를 돌려준다. 없으면 None."""
    x, y = point
    for box in boxes:
        x1, y1, x2, y2 = box[2]
        if x1 <= x <= x2 and y1 <= y <= y2:
            return box
    return None


def draw_toolbar(image, boxes, current_color):
    """상자 줄을 그린다. 지금 고른 색 상자는 흰 테두리를 굵게 두른다."""
    for name, color, (x1, y1, x2, y2) in boxes:
        fill = GRAY if color is None else color
        cv2.rectangle(image, (x1, y1), (x2, y2), fill, cv2.FILLED)
        selected = color is not None and color == current_color
        cv2.rectangle(image, (x1, y1), (x2, y2), WHITE, 4 if selected else 1)
        if color is None:
            cv2.putText(image, name, (x1 + 8, y2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)


def combine(frame, canvas):
    """웹캠 화면 위에 canvas에 그린 선을 얹은 화면을 만든다."""
    line_mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY) > 0
    combined = frame.copy()
    combined[line_mask] = canvas[line_mask]
    return combined


class StableGesture:
    """손 모양이 STABLE_FRAMES 프레임 동안 같아야 바꾼다. 손을 바꾸는 도중의 한두 프레임 오판을 무시한다."""

    def __init__(self):
        self.value = NO_HAND
        self.candidate = NO_HAND
        self.count = 0

    def update(self, gesture):
        if gesture == self.value:
            self.count = 0
        elif gesture == self.candidate:
            self.count += 1
            if self.count >= STABLE_FRAMES:
                self.value = gesture
                self.count = 0
        else:
            self.candidate = gesture
            self.count = 1
            if STABLE_FRAMES <= 1:
                self.value = gesture
        return self.value


class Painter:
    """손 모양과 위치를 받아 canvas에 그리고 지운다. (카메라 없이도 시험할 수 있게 따로 둔다)"""

    def __init__(self, frame_width, frame_height):
        self.canvas = np.zeros((frame_height, frame_width, 3), np.uint8)
        self.boxes = make_toolbar(frame_width)
        self.color = COLORS[0][1]
        self.previous_draw = None      # 바로 전 프레임에 그리던 검지 끝 위치 (그리던 중이 아니면 None)
        self.previous_erase = None     # 바로 전 프레임의 지우개 위치

    def update(self, gesture, index_tip=None, palm=None):
        # 1) 검지 끝을 상자에 대면 색을 바꾸거나 모두 지운다. 상자 위에서는 그리지 않는다.
        #    주먹일 때는 접힌 검지 끝이 우연히 상자에 닿을 수 있으므로 DRAW, MOVE일 때만 본다.
        if gesture in (DRAW, MOVE) and index_tip is not None:
            box = box_at(self.boxes, index_tip)
            if box is not None or index_tip[1] < TOOLBAR_HEIGHT:
                if box is not None:
                    color = box[1]
                    if color is None:
                        self.canvas[:] = 0
                    else:
                        self.color = color       # 앞으로 그릴 선의 색만 바뀐다
                self.previous_draw = None
                self.previous_erase = None
                return

        # 2) DRAW: 바로 전 위치와 이어 선을 긋는다. DRAW가 아니면 끊어서, 다시 DRAW가 되면 새 선이 시작된다.
        if gesture == DRAW and index_tip is not None:
            if self.previous_draw is not None:
                cv2.line(self.canvas, self.previous_draw, index_tip, self.color, LINE_THICKNESS, cv2.LINE_AA)
            self.previous_draw = index_tip
        else:
            self.previous_draw = None

        # 3) ERASE: 손바닥 가운데가 지나간 자리를 굵게 검은색(빈 곳)으로 칠한다.
        if gesture == ERASE and palm is not None:
            if self.previous_erase is not None:
                cv2.line(self.canvas, self.previous_erase, palm, (0, 0, 0), ERASER_RADIUS * 2)
            cv2.circle(self.canvas, palm, ERASER_RADIUS, (0, 0, 0), cv2.FILLED)
            self.previous_erase = palm
        else:
            self.previous_erase = None


def main():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("웹캠을 열지 못했습니다.")
        raise SystemExit(1)

    hand_landmarker = create_hand_landmarker()
    painter = None
    stable = StableGesture()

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
            if painter is None:
                painter = Painter(frame_width, frame_height)

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            timestamp_ms = int((time.monotonic() - start_time) * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms
            result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)

            # 손 모양과 위치 읽기
            index_tip = palm = None
            if result.hand_landmarks:
                points = to_pixels(result.hand_landmarks[0], frame_width, frame_height)
                gesture = stable.update(read_gesture(points))
                index_tip = tuple(int(v) for v in points[INDEX_TIP])
                palm = tuple(int(v) for v in points[list(PALM_POINTS)].mean(axis=0))
            else:
                gesture = stable.update(NO_HAND)

            painter.update(gesture, index_tip, palm)

            # 화면 만들기: 웹캠 + 선 + 상자 줄 + 손 모양 글자 + 지금 위치 표시
            display = combine(frame_bgr, painter.canvas)
            draw_toolbar(display, painter.boxes, painter.color)
            cv2.putText(display, gesture, (10, TOOLBAR_HEIGHT + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, WHITE, 3)
            if gesture == ERASE and palm is not None:
                cv2.circle(display, palm, ERASER_RADIUS, WHITE, 2)
            elif gesture in (DRAW, MOVE) and index_tip is not None:
                filled = cv2.FILLED if gesture == DRAW else 2      # 그릴 때는 속을 채운 원
                cv2.circle(display, index_tip, 10, painter.color, filled, cv2.LINE_AA)
                cv2.circle(display, index_tip, 10, WHITE, 1, cv2.LINE_AA)

            cv2.imshow(WINDOW_NAME, display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        hand_landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
