"""d7_lane.py : 로봇 카메라 화면에서 노란 선(왼쪽)과 흰 선(오른쪽)을 찾고 차로 중심에 점을 찍는다.

실행: python d7_lane.py 1 tow   (코스 1, 틀이 로봇을 끌고 감)
      python d7_lane.py 2 tow   (코스 2, 급커브)
"""
import cv2
import numpy as np

# HSV 범위: 노란 선은 색이 진하고 밝다. 흰 선은 색이 거의 없고 아주 밝다.
YELLOW_LOWER, YELLOW_UPPER = np.array([20, 100, 100]), np.array([35, 255, 255])
WHITE_LOWER, WHITE_UPPER = np.array([0, 0, 180]), np.array([179, 40, 255])

ROI_TOP = 150          # 이 줄 아래(로봇 가까운 바닥)만 본다. 멀리 보이는 옆 길의 선을 피하려고
CENTER_ROW = 200       # 차로 중심 점을 찍는 줄 (점은 늘 이 높이에서 좌우로만 움직인다)
MIN_PIXELS = 30        # 이보다 작은 덩어리는 선으로 치지 않는다
NEAR_ROW = 200         # 덩어리의 아래쪽 끝이 이 줄보다 아래까지 와야 내 차로의 선으로 본다

YELLOW_PAINT = (0, 0, 255)     # 찾은 노란 선을 칠할 색: 빨강
WHITE_PAINT = (255, 0, 0)      # 찾은 흰 선을 칠할 색: 파랑
CENTER_COLOR = (0, 255, 0)     # 차로 중심 점과 LANE 글자: 초록
ROI_LINE_COLOR = (200, 200, 200)   # ROI 경계선: 밝은 회색


def find_masks(camera_bgr):
    """ROI_TOP 아래(가까운 바닥)에서만 노란 선과 흰 선의 마스크를 만든다.

    위쪽(벽과 먼 곳)은 지워서, 멀리 보이는 옆 길의 선은 칠하지도 쓰지도 않는다.
    """
    hsv = cv2.cvtColor(camera_bgr, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
    white = cv2.inRange(hsv, WHITE_LOWER, WHITE_UPPER)
    yellow[:ROI_TOP] = 0
    white[:ROI_TOP] = 0
    return yellow, white


def nearest_line(mask):
    """ROI 안의 덩어리 가운데 로봇에 가장 가까운(아래쪽 끝이 가장 낮은) 것의 무게중심. 없으면 None.

    급커브에서 내 선이 화면 밖으로 나가면 멀리 있는 옆 길의 선만 남는다.
    아래쪽 끝이 NEAR_ROW에 못 미치는 덩어리는 버려서, 그때는 '선이 없다'고 답한다.
    """
    roi = mask[ROI_TOP:]
    count, _, stats, centroids = cv2.connectedComponentsWithStats(roi)
    best = None
    for label in range(1, count):            # 0번은 배경
        area = stats[label, cv2.CC_STAT_AREA]
        if area < MIN_PIXELS:
            continue
        bottom = stats[label, cv2.CC_STAT_TOP] + stats[label, cv2.CC_STAT_HEIGHT] + ROI_TOP
        if bottom < NEAR_ROW:
            continue
        if best is None or (bottom, area) > best[0]:
            best = ((bottom, area), centroids[label])
    if best is None:
        return None
    x, y = best[1]
    return int(x), int(y) + ROI_TOP


def decide(camera_bgr):
    yellow, white = find_masks(camera_bgr)

    # 1. 보이는 노란 선과 흰 선을 서로 다른 색으로 칠한다 (화면에 그대로 보인다)
    camera_bgr[yellow > 0] = YELLOW_PAINT
    camera_bgr[white > 0] = WHITE_PAINT
    cv2.line(camera_bgr, (0, ROI_TOP), (camera_bgr.shape[1] - 1, ROI_TOP), ROI_LINE_COLOR, 1)

    # 2. 두 선이 모두 보이면 그 가운데에 점을 찍고 가로 위치를 LANE으로 쓴다
    #    (노란 선은 왼쪽, 흰 선은 오른쪽이어야 한다)
    left = nearest_line(yellow)
    right = nearest_line(white)
    if left is not None and right is not None and left[0] < right[0]:
        center_x = (left[0] + right[0]) // 2
        cv2.circle(camera_bgr, (center_x, CENTER_ROW), 5, CENTER_COLOR, -1)
        cv2.putText(camera_bgr, f"LANE {center_x}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, CENTER_COLOR, 1, cv2.LINE_AA)

    # 3. 한쪽 선이 없어도 아무것도 하지 않고 넘어간다 (오류 없이 계속 돈다)
    return 0.1, 0.0


import robot_race
robot_race.run(decide)
