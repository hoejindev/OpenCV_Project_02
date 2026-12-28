# 투명 망토 (영상 파일 버전): 웹캠 대신 d4_test.mp4로 투명 망토를 만든다.
#   1) 첫 프레임은 사람이 없는 화면이므로 배경으로 저장한다.
#   2) 그다음 프레임부터 초록 천의 마스크를 만들어, 천 자리에 배경을 넣는다.
#   다른 파일을 import하지 않는 독립 프로그램이다.

# OpenCV가 터미널에 띄우는 [WARN] 같은 로그를 끈다. cv2를 import하기 전에 정해야 적용된다.
import os
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_PATH = os.path.join(BASE_DIR, "d4_test.mp4")

WINDOW_NAME = "Cloak"
MASK_WINDOW = "Mask"

# 천이라고 판단할 HSV 색 범위 (OpenCV의 H는 0~179, S와 V는 0~255)
#   H 35~85: 초록색
#   S 80 이상: 왼쪽 아래 화분은 칙칙한 초록(S 약 40~65)이라 빼고, 진한 초록 천(S 약 170~200)만
#   V 0 이상: 화분(V 120~185)과 천의 그늘(V 약 100)은 밝기로는 가를 수 없어서 제한하지 않는다
LOWER = np.array([35, 80, 0])
UPPER = np.array([85, 255, 255])

MIN_AREA = 1500         # 이보다 작은 흰 덩어리는 천이 아니라 잡티로 보고 지운다
HOLE_MIN_AREA = 500     # 천 안의 구멍 중 이보다 크면 손 같은 다른 물체로 보고 남긴다

# 작은 점을 지우고(열기) 작은 구멍을 메우는(닫기) 데 쓰는 둥근 붓
KERNEL_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
KERNEL_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
# 마지막에 마스크를 사방으로 2픽셀 넓히는(팽창) 붓.
# 천 가장자리는 배경과 색이 섞여 채도가 옅어지므로 범위에서 빠지고 초록 테두리로 남는데, 그만큼 덮는다.
KERNEL_GROW = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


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

    # 3) 가장자리에 남는 초록 테두리까지 덮도록 마스크를 조금 넓힌다.
    clean = cv2.dilate(clean, KERNEL_GROW)
    return clean


def main():
    capture = cv2.VideoCapture(VIDEO_PATH)
    if not capture.isOpened():
        print(f"영상을 열지 못했습니다: {VIDEO_PATH}")
        raise SystemExit(1)

    # 영상의 원래 속도대로 보여 주려고 한 프레임을 띄울 시간(ms)을 구한다.
    fps = capture.get(cv2.CAP_PROP_FPS)
    delay = int(1000 / fps) if fps > 0 else 33

    try:
        # 1) 첫 프레임 = 사람이 없는 배경
        ok, background = capture.read()
        if not ok:
            print("영상에서 첫 프레임을 읽지 못했습니다.")
            return

        # 2) 그다음 프레임부터 끝까지
        while True:
            ok, frame = capture.read()
            if not ok:          # 영상이 끝남
                break

            mask = make_mask(frame)

            # 마스크가 흰 곳(255)에는 배경을, 나머지에는 지금 프레임을 넣는다.
            result = frame.copy()
            result[mask == 255] = background[mask == 255]

            cv2.imshow(WINDOW_NAME, result)
            cv2.imshow(MASK_WINDOW, mask)

            if cv2.waitKey(delay) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
