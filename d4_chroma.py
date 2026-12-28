# 크로마키: 초록 천이 있는 자리에 그림(날씨 예보, 우주)을 보여 준다.
#   1 / 2 : d4_background1.jpg / d4_background2.jpg 보여 주기
#   m     : 천 색만 남기고 나머지는 흑백인 화면 <-> 그림 화면
#   s     : 지금 보이는 결과 화면을 d4_result.jpg로 저장
#   Mask 창의 슬라이더로 실행 중에 색 범위(H, S, V의 최소·최대)를 바꾼다.
import os

# 웹캠 영상 보여 주기는 d2_camera.py의 run을 그대로 쓴다.
# d2_camera가 OpenCV 로그 끄기를 설정하므로 cv2보다 먼저 import한다.
from d2_camera import run
from d4_cloak_1 import LOWER, UPPER, make_mask   # 천을 찾는 방법은 d4_cloak.py와 같다

import cv2
import numpy as np

WINDOW_NAME = "Chroma"
MASK_WINDOW = "Mask"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BACKGROUND_FILES = {1: "d4_background1.jpg", 2: "d4_background2.jpg"}
RESULT_PATH = os.path.join(BASE_DIR, "d4_result.jpg")

EDGE_GROW = 3           # 천 가장자리의 초록 테두리를 덮도록 마스크를 이만큼(픽셀) 넓힌다
EDGE_SOFT = 11          # 경계를 부드럽게 할 흐림 크기 (홀수). 클수록 경계가 넓게 섞인다

GREEN = (0, 255, 0)     # OpenCV 색은 BGR 순서

# 슬라이더: (이름, 처음 값, 최댓값). OpenCV의 H는 0~179, S와 V는 0~255
TRACKBARS = [
    ("H min", int(LOWER[0]), 179), ("H max", int(UPPER[0]), 179),
    ("S min", int(LOWER[1]), 255), ("S max", int(UPPER[1]), 255),
    ("V min", int(LOWER[2]), 255), ("V max", int(UPPER[2]), 255),
]

backgrounds = {}
for number, file_name in BACKGROUND_FILES.items():
    path = os.path.join(BASE_DIR, file_name)
    image = cv2.imread(path)
    if image is None:
        print(f"배경 그림({file_name})을 읽지 못했습니다: {path}")
        print("python d4_make_backgrounds.py 로 먼저 만들어 주세요.")
        raise SystemExit(1)
    backgrounds[number] = image

# 프로그램이 도는 동안 바뀌는 값들
state = {
    "picture": 1,       # 지금 고른 그림 번호
    "color_mode": False,  # True면 천 색만 남기고 나머지는 흑백
}


def read_range():
    """슬라이더에서 지금의 색 범위를 읽는다."""
    values = [cv2.getTrackbarPos(name, MASK_WINDOW) for name, _, _ in TRACKBARS]
    lower = np.array(values[0::2])      # H min, S min, V min
    upper = np.array(values[1::2])      # H max, S max, V max
    return lower, upper


def soft_alpha(mask):
    """0/255 마스크를 경계가 부드러운 0.0~1.0 비율(알파)로 바꾼다."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EDGE_GROW + 1,) * 2)
    grown = cv2.dilate(mask, kernel)                       # 초록 테두리까지 덮게 조금 넓히고
    soft = cv2.GaussianBlur(grown, (EDGE_SOFT, EDGE_SOFT), 0)   # 경계를 흐려서 부드럽게
    return soft.astype(np.float32)[:, :, None] / 255.0


def remove_green_spill(frame, alpha):
    """경계 부분(알파가 0과 1 사이)에 남은 초록빛을 빼서 테두리가 눈에 띄지 않게 한다."""
    edge = (alpha[:, :, 0] > 0) & (alpha[:, :, 0] < 1)
    b, g, r = frame[:, :, 0], frame[:, :, 1], frame[:, :, 2]
    limit = np.maximum(b, r)            # 초록이 파랑·빨강 중 큰 쪽보다 크면 그만큼 줄인다
    cleaned = frame.copy()
    cleaned[:, :, 1] = np.where(edge, np.minimum(g, limit), g)
    return cleaned


def draw_chroma(frame):
    """천 자리를 그림(또는 흑백 배경 위의 천 색)으로 바꾸고 안내 글자를 적는다."""
    h, w = frame.shape[:2]
    lower, upper = read_range()
    mask = make_mask(frame, lower, upper)
    cv2.imshow(MASK_WINDOW, mask)
    percent = 100.0 * np.count_nonzero(mask) / mask.size

    if state["color_mode"]:
        # 천은 원래 색 그대로, 나머지는 흑백
        alpha = cv2.GaussianBlur(mask, (EDGE_SOFT, EDGE_SOFT), 0).astype(np.float32)[:, :, None] / 255.0
        gray = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        result = frame * alpha + gray * (1 - alpha)
        mode_text = "COLOR KEEP"
    else:
        # 그림은 화면 전체 크기에 맞춰 늘리고, 천 자리에만 보이게 한다 (천을 따라 움직이지 않음)
        picture = cv2.resize(backgrounds[state["picture"]], (w, h))
        alpha = soft_alpha(mask)
        person = remove_green_spill(frame, alpha)
        result = picture * alpha + person * (1 - alpha)
        mode_text = f"PICTURE {state['picture']}"

    frame[:] = result.astype(np.uint8)

    cv2.putText(frame, f"{mode_text}  Color {percent:.1f}%", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, GREEN, 2)
    range_text = f"H {lower[0]}-{upper[0]}  S {lower[1]}-{upper[1]}  V {lower[2]}-{upper[2]}"
    cv2.putText(frame, range_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREEN, 2)


def handle_key(key, frame):
    if key in (ord("1"), ord("2")):
        state["picture"] = key - ord("0")
        state["color_mode"] = False
    elif key == ord("m"):
        state["color_mode"] = not state["color_mode"]
    elif key == ord("s"):
        cv2.imwrite(RESULT_PATH, frame)     # frame은 방금 창에 보여 준 결과 화면
        print(f"저장했습니다: {os.path.basename(RESULT_PATH)}")


def create_trackbars():
    cv2.namedWindow(MASK_WINDOW)
    for name, start, maximum in TRACKBARS:
        cv2.createTrackbar(name, MASK_WINDOW, start, maximum, lambda value: None)


if __name__ == "__main__":
    create_trackbars()
    run(WINDOW_NAME, draw_chroma, on_key=handle_key)
