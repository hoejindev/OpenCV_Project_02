# 투명 망토: 미리 저장해 둔 배경으로 초록 천이 있는 자리를 바꿔 끼운다.
#   1) 사람이 화면 밖으로 나간 상태에서 b를 눌러 배경을 저장한다.
#   2) 초록 천을 두르고 들어오면 천이 있는 자리에 저장한 배경이 보인다.

# 웹캠 영상 보여 주기는 d2_camera.py의 run을 그대로 쓴다.
# d2_camera가 OpenCV 로그 끄기를 설정하므로 cv2보다 먼저 import한다.
from d2_camera import run

import cv2
import numpy as np

WINDOW_NAME = "Cloak"
MASK_WINDOW = "Mask"

# 천이라고 판단할 HSV 색 범위 (OpenCV의 H는 0~179, S와 V는 0~255)
#   H 35~85: 초록색
#   S, V 0 이상: 색상(H)만으로 고른다. 테스트한 교실에는 초록색 물건이 없어서
#                천의 그늘과 반사까지 빠짐없이 잡히는 이 설정이 제일 깔끔했다.
#                칙칙한 초록 물건이 있거나 조명이 초록·노란빛이면 S를 20~40으로 올린다.
LOWER = np.array([35, 0, 0])
UPPER = np.array([85, 255, 255])

MIN_AREA = 1500         # 이보다 작은 흰 덩어리는 천이 아니라 잡티로 보고 지운다
HOLE_MIN_AREA = 500     # 천 안의 구멍 중 이보다 크면 손 같은 다른 물체로 보고 남긴다

RED = (0, 0, 255)       # OpenCV 색은 BGR 순서
GREEN = (0, 255, 0)

# 작은 점을 지우고(열기) 작은 구멍을 메우는(닫기) 데 쓰는 둥근 붓
KERNEL_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
KERNEL_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

# 프로그램이 도는 동안 바뀌는 값들
state = {
    "background": None,   # b를 누르면 저장되는 배경 (글자 없는 원래 화면)
    "raw": None,          # 방금 카메라에서 읽은, 아무것도 그리지 않은 화면
}


def make_mask(frame, lower=LOWER, upper=UPPER):
    """frame에서 천(lower~upper 색 범위)이 있는 곳은 255(흰색), 나머지는 0(검은색)인 마스크를 만든다."""
    blurred = cv2.GaussianBlur(frame, (7, 7), 0)      # 카메라 잡음 때문에 생기는 점을 줄인다
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.asarray(lower), np.asarray(upper))

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL_OPEN)     # 천 밖의 작은 흰 점 지우기
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL_CLOSE)   # 천 안의 작은 검은 구멍 메우기

    # 흰 덩어리의 바깥 테두리와 그 안의 구멍 테두리를 함께 찾는다
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    clean = np.zeros_like(mask)
    if hierarchy is None:       # 흰 곳이 하나도 없음
        return clean
    hierarchy = hierarchy[0]    # 각 테두리의 [다음, 이전, 첫 자식, 부모]

    # 1) 큰 덩어리만 테두리 안을 통째로 흰색으로 칠한다. 작은 덩어리는 깜빡이는 잡티로 보고 버린다.
    kept = set()
    for i, contour in enumerate(contours):
        is_outer = hierarchy[i][3] == -1
        if is_outer and cv2.contourArea(contour) >= MIN_AREA:
            cv2.drawContours(clean, contours, i, 255, thickness=cv2.FILLED)
            kept.add(i)

    # 2) 남긴 덩어리 안의 구멍 중 큰 것은 다시 검은색으로 뚫는다.
    #    천 위에 올린 손처럼 천이 아닌 것은 남기고, 작은 구멍(반사, 잡음)만 메운 셈이 된다.
    for i, contour in enumerate(contours):
        parent = hierarchy[i][3]
        if parent in kept and cv2.contourArea(contour) >= HOLE_MIN_AREA:
            cv2.drawContours(clean, contours, i, 0, thickness=cv2.FILLED)
    return clean


def draw_cloak(frame):
    """천 자리를 배경으로 바꾸고, Mask 창을 띄우고, 안내 글자를 적는다."""
    state["raw"] = frame.copy()     # b를 눌렀을 때 글자 없는 화면을 저장하기 위해

    mask = make_mask(frame)
    cv2.imshow(MASK_WINDOW, mask)

    background = state["background"]
    if background is not None and background.shape == frame.shape:
        # 마스크가 흰 곳은 배경, 검은 곳은 지금 화면
        frame[mask == 255] = background[mask == 255]
        status, color = "Background saved (b: save again)", GREEN
    else:
        status, color = "No background - leave the frame and press b", RED

    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    hsv_text = (f"H {LOWER[0]}-{UPPER[0]}  S {LOWER[1]}-{UPPER[1]}  "
                f"V {LOWER[2]}-{UPPER[2]}")
    cv2.putText(frame, hsv_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREEN, 2)


def handle_key(key, frame):
    if key == ord("b") and state["raw"] is not None:
        state["background"] = state["raw"].copy()
        print("배경을 저장했습니다.")


if __name__ == "__main__":
    run(WINDOW_NAME, draw_cloak, on_key=handle_key)
