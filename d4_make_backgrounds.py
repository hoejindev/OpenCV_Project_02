import cv2
import numpy as np

WIDTH = 640
HEIGHT = 480

# 첫 번째 그림: 날씨 예보 화면
weather_bgr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
for y in range(HEIGHT):
    weather_bgr[y, :] = (230 - y // 4, 170 - y // 6, 60)
cv2.rectangle(weather_bgr, (0, 0), (WIDTH, 60), (120, 60, 20), -1)
cv2.putText(weather_bgr, "WEATHER", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

cities = [("SEOUL", -3, 110), ("DAEJEON", 0, 310), ("BUSAN", 5, 510)]
for city_name, temperature, center_x in cities:
    cv2.circle(weather_bgr, (center_x, 190), 45, (0, 215, 255), -1)
    cv2.circle(weather_bgr, (center_x + 30, 215), 32, (245, 245, 245), -1)
    cv2.circle(weather_bgr, (center_x - 5, 222), 26, (245, 245, 245), -1)
    cv2.putText(weather_bgr, city_name, (center_x - 60, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(weather_bgr, str(temperature) + " C", (center_x - 40, 370), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

cv2.imwrite("d4_background1.jpg", weather_bgr)

# 두 번째 그림: 우주
space_bgr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
space_bgr[:] = (40, 10, 10)
random_generator = np.random.default_rng(4)
for star_number in range(250):
    star_x = int(random_generator.integers(0, WIDTH))
    star_y = int(random_generator.integers(0, HEIGHT))
    star_size = int(random_generator.integers(1, 3))
    cv2.circle(space_bgr, (star_x, star_y), star_size, (255, 255, 255), -1)
cv2.circle(space_bgr, (460, 170), 90, (60, 120, 230), -1)
cv2.ellipse(space_bgr, (460, 170), (150, 28), -20, 0, 360, (150, 200, 240), 6)
cv2.circle(space_bgr, (150, 360), 40, (200, 200, 200), -1)
cv2.circle(space_bgr, (135, 350), 9, (150, 150, 150), -1)
cv2.circle(space_bgr, (165, 372), 6, (150, 150, 150), -1)

cv2.imwrite("d4_background2.jpg", space_bgr)

print("saved d4_background1.jpg, d4_background2.jpg")