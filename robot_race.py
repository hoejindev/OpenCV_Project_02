"""robot_race.py : 로봇에 달린 카메라의 화면(1인칭)을 보고 달리는 틀. 고치지 않고 그대로 쓴다."""
import math
import sys

import cv2
import numpy as np

VIEW_WIDTH, VIEW_HEIGHT = 320, 240           # decide가 받는 화면의 크기
HORIZON, FOCAL, EYE_HEIGHT = 90, 160, 40     # 지평선의 줄 번호, 카메라의 초점 거리와 높이
MAX_LINEAR, MAX_ANGULAR = 0.22, 0.6          # 속도 명령의 범위 (m/s, rad/s)
PIXELS_PER_METER, SECONDS_PER_FRAME = 200, 0.1
HALF_LANE = 30                               # 차로 중심에서 차선까지의 거리 (지도 픽셀)
TIME_LIMIT = 3000                            # 이 프레임 수를 넘기면 시간 초과
YELLOW, WHITE = (0, 215, 255), (255, 255, 255)   # 왼쪽 차선, 오른쪽 차선 (BGR)
FLOOR, TILE = (40, 40, 40), (62, 62, 62)         # 바닥, 바닥의 타일 줄
# 코스는 (길이, 꺾는 각도) 조각을 이은 것이다. 각도가 양수면 왼쪽으로 굽는다.
HALF_1 = [(260, 0), (126, 90), (120, 0), (90, 30), (180, -60), (90, 30), (80, 0), (126, 90)]
HALF_2 = [(240, 0), (126, 180), (150, 0), (126, -180), (170, 0), (110, 90), (90, 0), (110, 90)]
COURSES = {1: HALF_1 * 2, 2: HALF_2 * 2}


def make_path(pieces, flip, start=(0.0, 0.0, math.pi / 2)):
    """조각들을 따라 1픽셀씩 걸어가며 길 가운데 점들과 그 자리의 방향을 만든다."""
    x, y, heading = start
    points, headings = [], []
    for length, degrees in pieces:
        for _ in range(length):
            heading += math.radians(degrees) / length * (-1 if flip else 1)
            x, y = x + math.cos(heading), y - math.sin(heading)
            points.append((x, y))
            headings.append(heading)
    return np.array(points), np.array(headings)


def side_line(points, headings, left):
    """길 가운데 점들에서 왼쪽으로 left만큼 떨어진 선의 점들."""
    shift = np.stack([-np.sin(headings), -np.cos(headings)], axis=1) * left
    return np.int32(points + shift).reshape(-1, 1, 2)


class Race:
    courses = COURSES
    window_name = "Robot Race"

    def __init__(self, options):
        self.options = options
        self.course = next((int(option) for option in options if option.isdigit()), 1)
        if self.course not in self.courses:
            raise SystemExit("코스 번호는 " + ", ".join(str(number) for number in self.courses) + "입니다")
        self.flip = "flip" in options
        self.path, self.headings = make_path(self.pieces(), self.flip)
        self.roads = [(self.path, self.headings)] + self.side_roads()
        corner = np.min([points.min(axis=0) for points, _ in self.roads], axis=0) - 80
        for points, _ in self.roads:
            points -= corner
        size = np.max([points.max(axis=0) for points, _ in self.roads], axis=0) + 80
        self.world = self.draw_world(int(size[0]), int(size[1]))
        self.map_scale = 120 / max(size)
        self.small_map = cv2.resize(self.world, None, fx=self.map_scale, fy=self.map_scale, interpolation=cv2.INTER_AREA)
        self.small_map = cv2.convertScaleAbs(self.small_map, alpha=2.0)
        shift = next((int(option[6:]) for option in options if option.startswith("shift=")), 0)
        self.start = min(max(shift, 0), 100)     # 출발 위치를 코스를 따라 옮긴다 (0~100픽셀)
        (self.x, self.y), self.heading = self.path[self.start], self.headings[self.start]
        self.progress, self.frames, self.result = self.start, 0, ""
        self.linear, self.angular = 0.0, 0.0

    def pieces(self):
        return self.courses[self.course]

    def side_roads(self):
        return []

    def draw_world(self, width, height):
        """위에서 본 바닥 그림을 그린다. 타일 줄이 있는 바닥 위에 노란 선과 흰 선."""
        world = np.full((height, width, 3), FLOOR, dtype=np.uint8)
        world[::50], world[:, ::50] = TILE, TILE
        lines = np.zeros_like(world)
        for points, headings in self.roads:
            cv2.polylines(lines, [side_line(points, headings, HALF_LANE)], False, YELLOW, 6, cv2.LINE_AA)
            cv2.polylines(lines, [side_line(points, headings, -HALF_LANE)], False, WHITE, 6, cv2.LINE_AA)
        for points, headings in self.roads:      # 갈림길에서 길을 가로지르는 선을 지운다
            cv2.polylines(lines, [side_line(points, headings, 0)], False, (0, 0, 0), 2 * HALF_LANE - 8)
        painted = lines.any(axis=2)
        world[painted] = lines[painted]
        return world

    def to_world(self, forward, left):
        """로봇 앞으로 forward, 왼쪽으로 left만큼 떨어진 바닥 점의 지도 좌표."""
        cos, sin = math.cos(self.heading), math.sin(self.heading)
        return self.x + forward * cos - left * sin, self.y - forward * sin - left * cos

    def render(self):
        """로봇 카메라가 보는 화면을 만든다. 바닥 그림을 원근 변환으로 눕혀 그린다."""
        world_points, view_points = [], []
        for forward in (FOCAL * EYE_HEIGHT / (VIEW_HEIGHT - HORIZON), 4000):
            for left in (forward, -forward):
                world_points.append(self.to_world(forward, left))
                view_points.append((VIEW_WIDTH / 2 - FOCAL * left / forward, HORIZON + FOCAL * EYE_HEIGHT / forward))
        matrix = cv2.getPerspectiveTransform(np.float32(world_points), np.float32(view_points))
        view = cv2.warpPerspective(self.world, matrix, (VIEW_WIDTH, VIEW_HEIGHT), borderValue=FLOOR)
        for row in range(HORIZON + 3):           # 지평선 위쪽은 회색 벽
            view[row] = 45 + row // 2
        return view

    def step(self, linear, angular):
        """속도 명령대로 한 프레임 움직이고, 이탈·완주·시간 초과를 검사한다."""
        self.linear = float(np.clip(linear, 0, MAX_LINEAR))
        self.angular = float(np.clip(angular, -MAX_ANGULAR, MAX_ANGULAR))
        self.heading += self.angular * SECONDS_PER_FRAME
        self.x, self.y = self.to_world(self.linear * SECONDS_PER_FRAME * PIXELS_PER_METER, 0)
        self.check()

    def tow(self):
        """견인: 틀이 로봇을 길 가운데로 끌고 간다."""
        spot = (self.progress + 4) % len(self.path)
        (self.x, self.y), self.heading = self.path[spot], self.headings[spot]
        self.check()

    def check(self):
        self.frames += 1
        ahead = (self.progress + np.arange(80)) % len(self.path)
        distances = np.hypot(self.path[ahead, 0] - self.x, self.path[ahead, 1] - self.y)
        self.progress += int(distances.argmin())
        if distances.min() > HALF_LANE:
            self.result = "OUT"
        elif self.progress >= self.start + len(self.path):
            self.result = "TOW END" if "tow" in self.options else "FINISH"
        elif self.frames >= TIME_LIMIT:
            self.result = "TIME OVER"

    def ask(self, decide, camera_bgr):
        return decide(camera_bgr)

    def screen(self, camera_bgr):
        """창에 띄울 그림: 크게 키운 로봇 화면, 구석의 작은 지도, 글자."""
        big = cv2.resize(camera_bgr, (640, 480))
        small = self.small_map.copy()
        cv2.circle(small, (int(self.x * self.map_scale), int(self.y * self.map_scale)), 3, (0, 0, 255), -1)
        big[8:8 + small.shape[0], 632 - small.shape[1]:632] = small
        text = f"frame {self.frames}  linear {self.linear:.2f}  angular {self.angular:+.2f}"
        cv2.putText(big, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(big, self.result, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
        return big


def run(decide, race_class=Race):
    options = sys.argv[1:]
    race = race_class(options)
    show = "nowindow" not in options
    while not race.result:
        camera_bgr = race.render()
        command = race.ask(decide, camera_bgr)
        try:
            linear, angular = command
            if not (math.isfinite(linear) and math.isfinite(angular)):
                raise ValueError
        except (TypeError, ValueError):
            raise SystemExit("decide는 linear, angular 두 숫자를 반환해야 합니다")
        if "tow" in options:
            race.tow()
        else:
            race.step(linear, angular)
        if show:
            cv2.imshow(race.window_name, race.screen(camera_bgr))
            if cv2.waitKey(1 if race.result else 30) & 0xFF == ord("q"):
                race.result = "QUIT"
    name = "course " + str(race.course) + (" flip" if race.flip else "")
    print(name, race.result, "frames", race.frames)
    if show and race.result != "QUIT":
        cv2.imshow(race.window_name, race.screen(camera_bgr))
        cv2.waitKey(0)