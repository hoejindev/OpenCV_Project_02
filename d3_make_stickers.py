import cv2
import numpy as np

# 색은 (파랑, 초록, 빨강, 알파) 순서입니다. 알파 0은 투명, 255는 불투명입니다.
BLACK = (30, 30, 30, 255)
LENS = (40, 30, 20, 200)
RED = (40, 40, 220, 255)
WHITE = (245, 245, 245, 255)

# 선글라스: 가로 400, 세로 140. 렌즈는 조금 비치게 알파를 200으로 둡니다.
sunglasses_bgra = np.zeros((140, 400, 4), dtype=np.uint8)
cv2.ellipse(sunglasses_bgra, (110, 75), (85, 55), 0, 0, 360, LENS, -1)
cv2.ellipse(sunglasses_bgra, (290, 75), (85, 55), 0, 0, 360, LENS, -1)
cv2.ellipse(sunglasses_bgra, (110, 75), (85, 55), 0, 0, 360, BLACK, 10)
cv2.ellipse(sunglasses_bgra, (290, 75), (85, 55), 0, 0, 360, BLACK, 10)
cv2.line(sunglasses_bgra, (185, 55), (215, 55), BLACK, 10)
cv2.line(sunglasses_bgra, (25, 60), (0, 45), BLACK, 10)
cv2.line(sunglasses_bgra, (375, 60), (399, 45), BLACK, 10)
cv2.imwrite("sunglasses.png", sunglasses_bgra)

# 모자: 가로 400, 세로 300. 맨 아래의 흰 띠가 이마에 닿는 부분입니다.
hat_bgra = np.zeros((300, 400, 4), dtype=np.uint8)
hat_points = np.array([[60, 250], [340, 250], [300, 40]], dtype=np.int32)
cv2.fillPoly(hat_bgra, [hat_points], RED)
cv2.rectangle(hat_bgra, (30, 230), (370, 290), WHITE, -1)
cv2.circle(hat_bgra, (300, 40), 35, WHITE, -1)
cv2.imwrite("hat.png", hat_bgra)

# 코: 가로 120, 세로 120. 빨간 공 위에 흰 반사광이 있습니다.
nose_bgra = np.zeros((120, 120, 4), dtype=np.uint8)
cv2.circle(nose_bgra, (60, 60), 55, RED, -1)
cv2.circle(nose_bgra, (42, 40), 14, (235, 235, 255, 255), -1)
cv2.imwrite("nose.png", nose_bgra)

# 마스크: 가로 400, 세로 240. 입과 코 아래를 가리는 하얀 마스크입니다.
# 마스크 본체의 가운데는 (200, 120)이고, 본체의 가로는 280(60~340)입니다.
GRAY = (200, 200, 200, 255)
mask_bgra = np.zeros((240, 400, 4), dtype=np.uint8)
# 귀걸이 끈은 그리지 않습니다. d3_mosaic.py가 얼굴 방향에 맞춰 매 프레임 그립니다.
# 본체: 모서리가 둥근 하얀 사각형 (가운데 사각형 2개 + 네 모서리 원)
cv2.rectangle(mask_bgra, (90, 40), (310, 200), WHITE, -1)
cv2.rectangle(mask_bgra, (60, 70), (340, 170), WHITE, -1)
for cx, cy in [(90, 70), (310, 70), (90, 170), (310, 170)]:
    cv2.circle(mask_bgra, (cx, cy), 30, WHITE, -1)
# 주름: 가로로 그은 회색 선 3개
for y in [90, 120, 150]:
    cv2.line(mask_bgra, (80, y), (320, y), GRAY, 3)
cv2.imwrite("mask.png", mask_bgra)

# 산타 수염: 가로 400, 세로 360. 콧수염 아래로 입 구멍이 뚫려 있고, 그 아래로 턱수염이 몽글몽글 내려옵니다.
# 입 구멍의 가운데는 (200, 150)이고, 콧수염의 가로는 300(50~350)입니다.
beard_bgra = np.zeros((360, 400, 4), dtype=np.uint8)
# 턱수염: 큰 타원 하나 + 테두리를 따라 놓은 원들로 구름처럼 몽글몽글하게
cv2.ellipse(beard_bgra, (200, 190), (150, 130), 0, 0, 360, WHITE, -1)
for angle in range(0, 181, 20):
    x = int(200 + 150 * np.cos(np.radians(angle)))
    y = int(190 + 130 * np.sin(np.radians(angle)))
    cv2.circle(beard_bgra, (x, y), 38, WHITE, -1)
# 결: 턱수염 안쪽의 연한 회색 곡선
for dx in [-80, 0, 80]:
    cv2.ellipse(beard_bgra, (200 + dx, 250), (25, 45), 0, 20, 160, GRAY, 3)
# 입 구멍: 알파 0으로 칠해서 진짜 입이 보이게
cv2.ellipse(beard_bgra, (200, 150), (50, 22), 0, 0, 360, (0, 0, 0, 0), -1)
# 콧수염: 바깥쪽 끝이 아래로 처진 타원 두 개.
# 회색 테두리를 두껍게 먼저 그리고 그 위를 흰색으로 칠해서,
# 두 타원이 겹친 곳에는 선이 없고 바깥 둘레에만 테두리가 남게 한다.
MUSTACHE = [(135, 110, -12), (265, 110, 12)]   # (가운데 x, 가운데 y, 기울기)
for cx, cy, tilt in MUSTACHE:
    cv2.ellipse(beard_bgra, (cx, cy), (88, 35), tilt, 0, 360, GRAY, -1)
for cx, cy, tilt in MUSTACHE:
    cv2.ellipse(beard_bgra, (cx, cy), (85, 32), tilt, 0, 360, WHITE, -1)
cv2.imwrite("beard.png", beard_bgra)

for file_name in ["sunglasses.png", "hat.png", "nose.png", "mask.png", "beard.png"]:
    sticker_bgra = cv2.imread(file_name, cv2.IMREAD_UNCHANGED)
    print(file_name, sticker_bgra.shape)