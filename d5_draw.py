# 손가락 그림판: 웹캠 앞에서 검지를 움직이면 검지 끝이 지나간 자리에 선이 그려진다.
#   c: 선 모두 지우기   s: 화면을 d5_draw.png로 저장   q: 끝내기
#
# 손 관절 21개 번호: 0 손목, 4 엄지 끝, 8 검지 끝, 12 중지 끝, 16 약지 끝, 20 소지 끝

import os
import time

import cv2
import mediapipe as mp
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
SAVE_PATH = os.path.join(BASE_DIR, "d5_draw.png")

WINDOW_NAME = "Draw"
INDEX_TIP = 8               # 검지 끝 관절 번호

LINE_COLOR = (0, 0, 255)    # 선: 빨강 (OpenCV 색은 BGR 순서)
LINE_THICKNESS = 6
TIP_COLOR = (0, 255, 255)   # 검지 끝 원: 노랑
TIP_RADIUS = 10
TEXT_COLOR = (255, 255, 255)


def create_hand_landmarker():
    """손 관절을 찾는 탐지기를 만든다. (처음 한 번)"""
    hand_options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(hand_options)


def find_index_tip(result, frame_width, frame_height):
    """탐지 결과에서 검지 끝의 화면 좌표 (x, y)를 돌려준다. 손이 없으면 None."""
    if not result.hand_landmarks:
        return None
    tip = result.hand_landmarks[0][INDEX_TIP]       # 첫 번째 손의 8번 관절
    return int(tip.x * frame_width), int(tip.y * frame_height)


def draw_stroke(canvas, previous_point, point):
    """canvas에 바로 전 위치에서 지금 위치까지 선을 긋는다.
    점만 찍으면 손을 빨리 움직일 때 점 사이가 벌어지므로, 두 위치를 선으로 이어 끊기지 않게 한다."""
    if previous_point is not None and point is not None:
        cv2.line(canvas, previous_point, point, LINE_COLOR, LINE_THICKNESS, cv2.LINE_AA)


def combine(frame, canvas):
    """웹캠 화면 위에 canvas에 그린 선을 얹은 화면을 만든다."""
    line_mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY) > 0    # 선이 있는 곳
    combined = frame.copy()
    combined[line_mask] = canvas[line_mask]
    return combined


def main():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("웹캠을 열지 못했습니다.")
        raise SystemExit(1)

    hand_landmarker = create_hand_landmarker()

    canvas = None               # 선만 그려 두는 검은 도화지. 웹캠 화면과 따로 두어야 선이 계속 남는다.
    previous_point = None       # 바로 전 프레임의 검지 끝 위치. 손이 안 보이면 None.

    start_time = time.monotonic()
    last_timestamp_ms = -1

    try:
        while True:
            ok, frame_bgr = camera.read()
            if not ok:
                print("웹캠에서 프레임을 읽지 못했습니다.")
                break

            # 1) 거울처럼 좌우를 뒤집는다. 탐지도 뒤집은 화면에서 해야 좌표가 화면과 맞는다.
            frame_bgr = cv2.flip(frame_bgr, 1)
            frame_height, frame_width = frame_bgr.shape[:2]
            if canvas is None:
                canvas = np.zeros_like(frame_bgr)

            # 2) 프레임을 탐지기에 넘겨 결과를 받는다. (시간 값은 계속 커져야 한다)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            timestamp_ms = int((time.monotonic() - start_time) * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms
            result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)

            # 3) 검지 끝이 보이면 바로 전 위치와 선으로 잇는다.
            #    손이 사라지면 previous_point가 None이 되므로, 다른 곳에서 다시 나타나도
            #    뺀 곳과 넣은 곳이 이어지지 않고 새 선이 시작된다.
            point = find_index_tip(result, frame_width, frame_height)
            draw_stroke(canvas, previous_point, point)
            previous_point = point

            # 4) 웹캠 화면 + 선 (저장할 화면). 그 위에 검지 끝 원과 안내 글자는 보여 주기만 한다.
            combined = combine(frame_bgr, canvas)
            display = combined.copy()
            if point is not None:
                cv2.circle(display, point, TIP_RADIUS, TIP_COLOR, 2, cv2.LINE_AA)
            cv2.putText(display, "c: clear  s: save  q: quit", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_COLOR, 2)
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                canvas[:] = 0
                print("선을 모두 지웠습니다.")
            elif key == ord("s"):
                cv2.imwrite(SAVE_PATH, combined)
                print(f"{SAVE_PATH}에 저장했습니다.")
    finally:
        camera.release()
        hand_landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
