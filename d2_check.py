import cv2
import numpy as np

print(cv2.__version__)
print(cv2.__file__)

check_bgr = np.full((240, 320, 3), (0, 0, 255), dtype=np.uint8)
cv2.imshow("Check", check_bgr)
cv2.waitKey(3000)
cv2.destroyAllWindows()