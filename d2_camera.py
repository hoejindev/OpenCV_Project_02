import os

# OpenCV 자체의 [WARN]/[ERROR] 로그를 숨긴다 (cv2를 import하기 전에 설정해야 함)
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

import cv2

CAMERA_INDEX = 0


def run(window_name, process_frame=None, camera_index=CAMERA_INDEX, on_key=None):
    """웹캠 영상을 window_name 창에 계속 보여 준다. q를 누르면 끝난다.

    process_frame이 있으면 화면에 보여 주기 전에 프레임마다 process_frame(frame)을
    불러서, 그 함수가 frame 위에 그림을 그릴 수 있게 한다.
    on_key가 있으면 q가 아닌 키를 눌렀을 때 on_key(key, frame)을 부른다.
    frame은 방금 창에 보여 준 그림(네모와 글자 포함)이다.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"카메라 {camera_index}번을 열지 못했습니다.")
        cap.release()
        raise SystemExit(1)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("카메라에서 프레임을 읽지 못했습니다.")
                break

            if process_frame is not None:
                process_frame(frame)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if on_key is not None and key != 0xFF:   # 0xFF: 아무 키도 안 누름
                on_key(key, frame)
    finally:
        cap.release()
        cv2.destroyAllWindows()


def draw_size(frame):
    """프레임 왼쪽 위에 영상 크기(예: 640x480)를 적는다."""
    h, w = frame.shape[:2]
    cv2.putText(frame, f"{w}x{h}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)


if __name__ == "__main__":
    run("Camera", draw_size)
