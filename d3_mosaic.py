import math
import os

# 웹캠 영상 보여 주기는 d2_camera.py의 run을 그대로 쓴다.
# d2_camera가 OpenCV 로그 끄기를 설정하므로 cv2보다 먼저 import한다.
from d2_camera import run

import cv2
import numpy as np

WINDOW_NAME = "Mosaic"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "face_detection_yunet_2023mar.onnx")
SCORE_THRESHOLD = 0.7   # 이 값보다 신뢰도가 낮은 얼굴은 버린다

CELL_START = 16         # 시작할 때의 칸 크기(픽셀)
CELL_STEP = 4           # u/d 한 번에 바뀌는 양
CELL_MIN = 4
CELL_MAX = 64

GREEN = (0, 255, 0)     # OpenCV 색은 BGR 순서
YELLOW = (0, 255, 255)

if not os.path.exists(MODEL_PATH):
    print(f"얼굴 검출 모델 파일이 없습니다: {MODEL_PATH}")
    raise SystemExit(1)

# 숫자 키로 켜고 끄는 스티커: 번호 -> (화면에 적을 이름, 스티커 파일)
FILTERS = {
    1: ("GLASSES", "sunglasses.png"),
    2: ("HAT", "hat.png"),
    3: ("NOSE", "nose.png"),
    4: ("BEARD", "beard.png"),
    5: ("MASK", "mask.png"),
}
# 여러 스티커가 겹칠 때 그리는 순서: 나중에 그린 것이 위에 보인다
# (코는 콧수염 위에, 마스크는 코와 수염까지 덮게 맨 위에)
DRAW_ORDER = [2, 1, 4, 3, 5]

# 스티커 그림 안에서 화면의 두 점에 맞출 두 기준점 (d3_make_stickers.py에서 그린 값)
#   선글라스: 두 렌즈의 가운데
#   모자: 흰 띠의 왼쪽 끝과 오른쪽 끝 (띠의 세로 가운데 높이)
#   코: 빨간 공의 왼쪽 끝과 오른쪽 끝
#   산타 수염: 입 구멍 높이에서 콧수염의 왼쪽 끝과 오른쪽 끝
ANCHORS = {
    1: ((110, 75), (290, 75)),
    2: ((30, 260), (370, 260)),
    3: ((5, 60), (115, 60)),
    4: ((50, 150), (350, 150)),
}

# 마스크는 두 점 대신 본체의 네 모서리를 맞춘다 (왼쪽 위, 오른쪽 위, 오른쪽 아래, 왼쪽 아래).
# 고개를 돌리면 먼 쪽을 좁게 눌러서 입체감을 흉내 내기 위해서다.
MASK_CORNERS = np.float32([(60, 40), (340, 40), (340, 200), (60, 200)])
MASK_LOOP_COLOR = (200, 200, 200)   # 귀걸이 끈 색 (BGR)

# IMREAD_UNCHANGED: 투명도(알파) 채널까지 4채널(BGRA)로 읽는다
stickers = {}
for number, (name, file_name) in FILTERS.items():
    path = os.path.join(BASE_DIR, file_name)
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        print(f"투명 배경 스티커 그림({file_name})을 읽지 못했습니다: {path}")
        print("python d3_make_stickers.py 로 먼저 만들어 주세요.")
        raise SystemExit(1)
    stickers[number] = image

# 입력 크기는 프레임마다 setInputSize로 맞춘다
detector = cv2.FaceDetectorYN.create(MODEL_PATH, "", (320, 320), SCORE_THRESHOLD)

# 프로그램이 도는 동안 바뀌는 값들
state = {
    "mode": "MOSAIC",   # "MOSAIC" 또는 "BLUR"
    "cell": CELL_START,
    "on": set(),        # 켜진 스티커 번호들. 1~5로 켜고 끄고, 0으로 모두 끈다.
                        # 하나라도 켜져 있으면 모자이크 대신 스티커를 붙인다
}


def mosaic(roi, cell):
    """roi를 cell 크기의 칸으로 이루어진 모자이크로 만든다."""
    h, w = roi.shape[:2]
    # 칸이 얼굴보다 커도 0이 되지 않도록 최소 1칸은 남긴다
    small = cv2.resize(roi, (max(1, w // cell), max(1, h // cell)),
                       interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def blur(roi, cell):
    """roi를 흐리게 만든다. cell이 클수록 더 흐려진다."""
    k = cell * 2 + 1    # GaussianBlur의 커널 크기는 홀수여야 한다
    return cv2.GaussianBlur(roi, (k, k), 0)


def put_sticker(frame, sticker, src_a, src_b, dst_a, dst_b):
    """스티커 그림의 두 점(src_a, src_b)이 화면의 두 점(dst_a, dst_b)에 오도록
    스티커를 키우거나 줄이고, 돌리고, 옮겨서 frame 위에 얹는다."""
    src_dx, src_dy = src_b[0] - src_a[0], src_b[1] - src_a[1]
    dst_dx, dst_dy = dst_b[0] - dst_a[0], dst_b[1] - dst_a[1]
    src_len = math.hypot(src_dx, src_dy)
    dst_len = math.hypot(dst_dx, dst_dy)
    if dst_len < 1:
        return

    scale = dst_len / src_len                                  # 얼굴이 가까우면 커진다
    angle = math.degrees(math.atan2(dst_dy, dst_dx) - math.atan2(src_dy, src_dx))

    # 그림 속 두 점의 가운데를 중심으로 돌리고 키운 뒤, 화면 속 두 점의 가운데로 옮긴다
    src_mid = ((src_a[0] + src_b[0]) / 2, (src_a[1] + src_b[1]) / 2)
    dst_mid = ((dst_a[0] + dst_b[0]) / 2, (dst_a[1] + dst_b[1]) / 2)
    M = cv2.getRotationMatrix2D(src_mid, -angle, scale)   # OpenCV는 반시계가 +각도
    M[0, 2] += dst_mid[0] - src_mid[0]
    M[1, 2] += dst_mid[1] - src_mid[1]

    # 화면 크기의 투명한 판에 스티커를 옮겨 그린다.
    # 화면 밖으로 나간 부분은 저절로 잘리고, 빈 곳은 알파 0(투명)으로 채워진다.
    h, w = frame.shape[:2]
    layer = cv2.warpAffine(sticker, M, (w, h),
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

    blend_layer(frame, layer)


def blend_layer(frame, layer):
    """화면 크기의 BGRA 판(layer)을 알파 값으로 frame 위에 섞는다.
    알파 0은 원래 화면, 255는 스티커, 그 사이는 비쳐 보인다."""
    alpha = layer[:, :, 3:4].astype("float32") / 255.0
    frame[:] = (frame * (1 - alpha) + layer[:, :, :3] * alpha).astype("uint8")


def face_parts(face):
    """YuNet 얼굴 정보에서 눈·코·입 위치와 얼굴의 크기·방향을 꺼낸다.

    YuNet 얼굴 정보: 4~5 오른쪽 눈, 6~7 왼쪽 눈, 8~9 코끝,
    10~11 오른쪽 입꼬리, 12~13 왼쪽 입꼬리 (사람 기준 좌우라서 화면에서는 반대쪽)
    """
    eye_r, eye_l = face[4:6], face[6:8]      # 화면 왼쪽 눈, 화면 오른쪽 눈
    nose = face[8:10]
    mouth = (face[10:12] + face[12:14]) / 2  # 두 입꼬리의 가운데

    across = eye_l - eye_r                   # 화면 왼쪽 눈 -> 오른쪽 눈 방향
    d = math.hypot(across[0], across[1])     # 두 눈 사이 거리: 얼굴 크기의 기준
    if d < 1:
        return None
    u = across / d                           # 얼굴의 가로 방향 (고개를 기울이면 같이 기운다)
    up = u[[1, 0]] * (1, -1)                 # 얼굴의 위쪽 방향 (가로 방향에 수직)
    return eye_r, eye_l, nose, mouth, d, u, up


def sticker_targets(face, number):
    """얼굴의 눈·코·입 위치로, 스티커의 두 기준점이 놓일 화면 위 두 점을 계산한다."""
    parts = face_parts(face)
    if parts is None:
        return None
    eye_r, eye_l, nose, mouth, d, u, up = parts

    if number == 1:     # 선글라스: 두 렌즈를 두 눈에
        return eye_r, eye_l
    eye_mid = (eye_r + eye_l) / 2
    if number == 2:     # 모자: 흰 띠를 눈 위쪽 이마에, 띠 너비는 눈 사이의 2.4배
        center = eye_mid + up * 0.9 * d
        half = 1.2 * d
    elif number == 3:   # 코: 빨간 공을 코끝에, 지름은 눈 사이의 0.6배
        center = nose
        half = 0.3 * d
    else:               # 산타 수염: 입 구멍을 입에, 콧수염 너비는 눈 사이의 2배
        center = mouth
        half = 1.0 * d
    return center - u * half, center + u * half


def put_mask(frame, face):
    """마스크를 코와 입 위에 얹고, 귀가 있을 만한 곳까지 끈을 그린다.

    YuNet은 귀 위치를 알려 주지 않으므로 흉내만 낸다.
    - 귀 위치: 눈 높이보다 조금 아래, 얼굴 양옆이라고 어림한다.
    - 고개 돌림: 코끝이 두 눈의 가운데에서 옆으로 벗어난 정도로 어림한다.
      돌린 쪽(먼 쪽)은 마스크를 좁고 낮게 눌러서 입체감을 흉내 낸다.
    """
    parts = face_parts(face)
    if parts is None:
        return
    eye_r, eye_l, nose, mouth, d, u, up = parts
    eye_mid = (eye_r + eye_l) / 2

    # t > 0: 코가 화면 오른쪽으로 치우침 = 얼굴의 화면 오른쪽 절반이 멀어짐
    t = float(np.clip(np.dot(nose - eye_mid, u) / d * 1.5, -0.6, 0.6))

    center = nose * 0.6 + mouth * 0.4         # 코와 입의 가운데쯤
    half_w = 1.0 * d                          # 본체 너비는 눈 사이의 2배
    half_h = half_w * 160 / 280               # 그림 속 본체의 세로:가로 = 160:280
    left_w, right_w = half_w * (1 + t), half_w * (1 - t)
    left_h, right_h = half_h * (1 + 0.3 * t), half_h * (1 - 0.3 * t)

    corners = np.float32([
        center - u * left_w + up * left_h,    # 왼쪽 위
        center + u * right_w + up * right_h,  # 오른쪽 위
        center + u * right_w - up * right_h,  # 오른쪽 아래
        center - u * left_w - up * left_h,    # 왼쪽 아래
    ])

    # 귀걸이 끈: 마스크 위 모서리 -> 귀 -> 아래 모서리를 잇는 곡선.
    # 많이 돌린 쪽의 귀는 머리 뒤로 숨으므로 그 끈은 그리지 않는다.
    thickness = max(2, int(d / 25))
    for side, top, bottom, hidden in ((-1, corners[0], corners[3], t < -0.35),
                                      (+1, corners[1], corners[2], t > 0.35)):
        if hidden:
            continue
        ear = eye_mid + side * u * 1.35 * d * (1 - side * t) - up * 0.1 * d
        # 2차 베지어 곡선이 ear를 지나도록 조절점을 정한다
        control = 2 * ear - (top + bottom) / 2
        s_ = np.linspace(0, 1, 20)[:, None]
        curve = (1 - s_) ** 2 * top + 2 * (1 - s_) * s_ * control + s_ ** 2 * bottom
        cv2.polylines(frame, [curve.astype(np.int32)], False, MASK_LOOP_COLOR,
                      thickness, cv2.LINE_AA)

    # 본체: 네 모서리를 맞추는 원근 변환. 화면 밖으로 나간 부분은 저절로 잘린다.
    h, w = frame.shape[:2]
    M = cv2.getPerspectiveTransform(MASK_CORNERS, corners)
    layer = cv2.warpPerspective(stickers[5], M, (w, h),
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    blend_layer(frame, layer)


def draw_mosaic(frame):
    """얼굴을 찾아 네모 안쪽을 모자이크(또는 흐림)로 바꾸고 네모와 글자를 그린다."""
    h, w = frame.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(frame)   # 얼굴이 없으면 None
    if faces is None:
        faces = []

    # 가장 큰 얼굴(가로 x 세로 넓이 기준)의 번호
    largest = max(range(len(faces)),
                  key=lambda i: faces[i][2] * faces[i][3],
                  default=-1)

    for i, face in enumerate(faces):
        x, y, fw, fh = face[:4].astype(int)
        score = face[14]
        color = YELLOW if i == largest else GREEN

        # 얼굴이 화면 끝에 걸치면 네모가 화면 밖으로 나가므로 화면 안쪽만 쓴다
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + fw, w), min(y + fh, h)
        if state["on"]:
            for number in DRAW_ORDER:
                if number not in state["on"]:
                    continue
                if number == 5:
                    put_mask(frame, face)
                    continue
                targets = sticker_targets(face, number)
                if targets is not None:
                    put_sticker(frame, stickers[number], *ANCHORS[number], *targets)
        elif x2 > x1 and y2 > y1:
            roi = frame[y1:y2, x1:x2]
            if state["mode"] == "MOSAIC":
                frame[y1:y2, x1:x2] = mosaic(roi, state["cell"])
            else:
                frame[y1:y2, x1:x2] = blur(roi, state["cell"])

        cv2.rectangle(frame, (x, y), (x + fw, y + fh), color, 2)
        text_y = max(y - 8, 20)   # 얼굴이 화면 위쪽 끝에 있어도 글자가 보이게
        cv2.putText(frame, f"FACE {score:.2f}", (x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # 첫째 줄: 켜진 스티커 (예: 1 GLASSES 2 HAT). 하나도 없으면 0 NONE
    if state["on"]:
        first = " ".join(f"{n} {FILTERS[n][0]}" for n in sorted(state["on"]))
    else:
        first = "0 NONE"
    # 스티커를 여러 개 켜면 글자가 길어지므로 화면 너비에 들어갈 때까지 줄인다
    first_scale = 1.0
    while first_scale > 0.4 and \
            cv2.getTextSize(first, cv2.FONT_HERSHEY_SIMPLEX, first_scale, 2)[0][0] > w - 20:
        first_scale -= 0.1
    cv2.putText(frame, first, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, first_scale, GREEN, 2)

    # 다음 줄들: 스티커가 없을 때는 모자이크 방식과 칸 크기, 그리고 얼굴 수
    lines = []
    if not state["on"]:
        lines.append(f"{state['mode']} {state['cell']}")
    lines.append(f"Faces {len(faces)}")
    for row, text in enumerate(lines, start=1):
        cv2.putText(frame, text, (10, 30 + 35 * row),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, GREEN, 2)


def handle_key(key, frame):
    if key == ord("u"):
        state["cell"] = min(state["cell"] + CELL_STEP, CELL_MAX)
    elif key == ord("d"):
        state["cell"] = max(state["cell"] - CELL_STEP, CELL_MIN)
    elif key == ord("m"):
        state["mode"] = "BLUR" if state["mode"] == "MOSAIC" else "MOSAIC"
    elif key == ord("0"):
        state["on"].clear()                  # 스티커 모두 끄기
    elif ord("1") <= key <= ord("5"):
        number = key - ord("0")
        state["on"] ^= {number}              # 켜져 있으면 끄고, 꺼져 있으면 켠다


if __name__ == "__main__":
    run(WINDOW_NAME, draw_mosaic, on_key=handle_key)
