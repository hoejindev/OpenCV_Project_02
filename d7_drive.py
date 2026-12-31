"""d7_drive.py : 로봇 카메라 화면만 보고 차로 가운데를 따라 코스를 완주한다.

실행: python d7_drive.py 1            (코스 1)
      python d7_drive.py 1 flip       (좌우가 뒤집힌 코스 1)
      python d7_drive.py 1 shift=40   (출발 위치를 코스를 따라 옮김, 0~100)
      python d7_drive.py 2            (급커브 코스 2, 2 flip도 된다)

방법
1. HSV로 노란 선(왼쪽)과 흰 선(오른쪽)을 찾고, 로봇에 가장 가까운 덩어리만 쓴다.
2. 선의 픽셀을 바닥 좌표(로봇 앞으로 몇 픽셀, 왼쪽으로 몇 픽셀)로 바꾼다.
   화면은 원근 때문에 멀수록 좁아 보이므로, 바닥 좌표로 바꿔야 실제 거리를 비교할 수 있다.
3. 선 위 가장 가까운 부분에서 '선의 방향'을 구하고, 그 방향에 수직으로 HALF_LANE만큼
   들어간 곳을 차로 가운데로 잡는다. 급커브에서는 화면에 바깥 선만 보이는데, 이렇게 해야
   바깥 선 하나로도 가운데를 제대로 짐작할 수 있다.
4. 그 가운데 점을 지나가는 원을 그리며 돈다(pure pursuit).
5. 속도는 FAST(0.22)와 SLOW(0.10) 두 가지다. 평소에는 FAST로 달리고,
   많이 돌아야 할 때만 SLOW로 줄인다. 회전 속도 = 직진 속도 × 곡률 이고
   회전 속도는 0.6까지만 낼 수 있어서, U턴처럼 급한 곳은 천천히 가야 돌 수 있다.
6. 화면에는 목표 방향을 초록 점(늘 같은 높이)으로, 지금 속도를 FAST/SLOW 글자로 보여 준다.
7. 명령은 그때 받은 화면 한 장에서 구한 값으로만 정한다.
"""
import cv2
import numpy as np

# 화면과 카메라 (robot_race.py의 값과 같다)
VIEW_WIDTH = 320       # 화면 가로
HORIZON = 90           # 지평선의 줄 번호. 92번 줄까지는 벽
FOCAL = 160            # 카메라의 초점 거리 (픽셀)
EYE_HEIGHT = 40        # 카메라의 높이 (지도 픽셀)
HALF_LANE = 30         # 차로 가운데에서 차선까지의 거리 (지도 픽셀)
PIXELS_PER_METER = 200 # 지도 1m = 200픽셀

FAST, SLOW = 0.22, 0.10   # 두 가지 직진 속도 (m/s)
SLOW_TURN = 0.9        # FAST로 달릴 때 필요한 회전 속도가 이보다 크면 SLOW로 줄인다 (rad/s)
                       # 0.6~0.9 사이는 틀이 0.6으로 잘라 써도 FAST로 버틸 만큼만 굽은 곳이다

YELLOW_LOWER, YELLOW_UPPER = np.array([20, 100, 100]), np.array([35, 255, 255])
WHITE_LOWER, WHITE_UPPER = np.array([0, 0, 180]), np.array([179, 40, 255])

ROI_TOP = 130          # 이 줄 아래만 본다
MIN_PIXELS = 30        # 이보다 작은 덩어리는 선으로 치지 않는다
NEAR_DISTANCE = 75     # 로봇에서 이 거리 안까지 들어오는 선만 내 차로의 선으로 본다 (지도 픽셀)
TANGENT_SPAN = 12      # 가장 가까운 점에서 이 거리 안의 점들로 선의 방향을 구한다

TARGET_COLOR = (0, 255, 0)     # 목표 점과 FAST/SLOW 글자: 초록
TARGET_ROW = 208               # 목표 점을 찍는 줄 (점은 이 높이에서 좌우로만 움직인다)


def find_masks(camera_bgr):
    """지평선 아래에서 노란 선과 흰 선의 마스크를 만든다."""
    hsv = cv2.cvtColor(camera_bgr, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
    white = cv2.inRange(hsv, WHITE_LOWER, WHITE_UPPER)
    yellow[:ROI_TOP] = 0
    white[:ROI_TOP] = 0
    return yellow, white


def to_floor(rows, cols):
    """화면의 픽셀을 바닥 좌표로 바꾼다. 로봇 앞으로 forward, 왼쪽으로 left (지도 픽셀)."""
    forward = FOCAL * EYE_HEIGHT / (rows - HORIZON)
    left = (VIEW_WIDTH / 2 - cols) * forward / FOCAL
    return np.stack([forward, left], axis=1)


def view_column(point):
    """바닥 좌표의 점이 보이는 방향을 화면의 가로 위치(0~319)로 바꾼다."""
    forward, left = point
    column = VIEW_WIDTH / 2 - FOCAL * left / max(forward, 1)
    return int(np.clip(column, 0, VIEW_WIDTH - 1))


def draw_status(camera_bgr, target, mode):
    """목표 점과 지금 속도(FAST/SLOW)를 화면에 그린다. target이 None이면 글자만 쓴다."""
    if target is not None:
        cv2.circle(camera_bgr, (view_column(target), TARGET_ROW), 5, TARGET_COLOR, -1)
    cv2.putText(camera_bgr, mode, (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, TARGET_COLOR, 1, cv2.LINE_AA)


def nearest_line(mask):
    """로봇에 가장 가까운 선 덩어리의 바닥 좌표 점들. 가까운 선이 없으면 None."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    best, best_distance = None, NEAR_DISTANCE
    for label in range(1, count):            # 0번은 배경
        if stats[label, cv2.CC_STAT_AREA] < MIN_PIXELS:
            continue
        rows, cols = np.nonzero(labels == label)
        points = to_floor(rows.astype(float), cols.astype(float))
        distance = np.hypot(points[:, 0], points[:, 1]).min()
        if distance < best_distance:
            best, best_distance = points, distance
    return best


def lane_center_from(points, center_on_right):
    """선 위 가장 가까운 부분에서 선의 방향을 구해, 수직으로 HALF_LANE 들어간 점을 돌려준다.

    center_on_right: 노란 선이면 True(가운데가 선의 오른쪽), 흰 선이면 False.
    """
    distances = np.hypot(points[:, 0], points[:, 1])
    near = points[distances < distances.min() + TANGENT_SPAN]
    anchor = near.mean(axis=0)
    # 주성분 분석: 점들이 가장 길게 퍼진 방향이 선의 방향이다
    _, _, axes = np.linalg.svd(near - anchor, full_matrices=False)
    tangent = axes[0]
    if tangent[0] < 0:                        # 로봇이 가는 쪽(앞)을 향하게 맞춘다
        tangent = -tangent
    right = np.array([tangent[1], -tangent[0]])   # 진행 방향의 오른쪽
    return anchor + (right if center_on_right else -right) * HALF_LANE


def decide(camera_bgr):
    yellow, white = find_masks(camera_bgr)

    guesses = []
    yellow_points, white_points = nearest_line(yellow), nearest_line(white)
    if yellow_points is not None:
        guesses.append(lane_center_from(yellow_points, center_on_right=True))
    if white_points is not None:
        guesses.append(lane_center_from(white_points, center_on_right=False))
    if not guesses:                           # 두 선이 다 안 보이면 천천히 곧게 간다
        draw_status(camera_bgr, None, "SLOW")
        return SLOW, 0.0

    target = np.mean(guesses, axis=0)
    # pure pursuit: 지금 자리에서 목표점을 지나가는 원의 곡률 = 2 × 옆 거리 / 거리²
    forward, left = target
    curvature = 2 * left / (forward ** 2 + left ** 2) * PIXELS_PER_METER    # 1/m
    # FAST로 달릴 때 필요한 회전 속도가 SLOW_TURN 이하면 FAST, 넘으면 SLOW
    mode = "FAST" if FAST * abs(curvature) <= SLOW_TURN else "SLOW"
    linear = FAST if mode == "FAST" else SLOW
    draw_status(camera_bgr, target, mode)
    return linear, linear * curvature


import robot_race
robot_race.run(decide)
