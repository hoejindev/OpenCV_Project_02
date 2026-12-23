# OpenCV_Project_02

웹캠 영상에서 얼굴과 물체를 찾아 화면에 표시하는 OpenCV 실습 프로그램 모음입니다.

| 파일 | 하는 일 | 창 이름 |
|---|---|---|
| `d2_check.py` | OpenCV가 제대로 설치됐는지 확인 (빨간 화면을 3초 동안 띄움) | `Check` |
| `d2_camera.py` | 웹캠 영상을 보여 주고 왼쪽 위에 영상 크기(예: `640x480`)를 표시 | `Camera` |
| `d2_face.py` | 얼굴을 찾아 네모와 신뢰도를 표시 | `Face` |
| `d2_object.py` | 물체를 찾아 네모와 이름·신뢰도를 표시 | `Object` |
| `d2_watch.py` | `d2_object.py`에 FPS, 장면 저장, 휴대전화 경고, 기준값 조절을 더한 프로그램 | `Watch` |

## 설치

Python 3.12와 웹캠이 필요합니다.

```bash
git clone https://github.com/hoejindev/OpenCV_Project_02.git
cd OpenCV_Project_02
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 실행

```bash
python d2_camera.py   # 다른 프로그램도 같은 방식으로 실행
```

모든 프로그램은 영상 창에서 `q`를 누르면 끝납니다.
카메라를 열지 못하면 창을 띄우지 않고 `카메라 0번을 열지 못했습니다.`를 출력한 뒤 끝납니다.

### d2_face.py — 얼굴 검출

- 찾은 얼굴마다 네모와 `FACE 0.93`처럼 신뢰도를 표시합니다.
- 가장 크게 잡힌 얼굴은 노란색, 나머지는 초록색입니다.
- 왼쪽 위에 `Faces 2`처럼 찾은 얼굴 수를 표시합니다.

### d2_object.py — 물체 검출

- 찾은 물체마다 네모와 `cup 0.85`처럼 영문 이름과 신뢰도를 표시합니다.
- 사람(`person`)은 파란색, 그 밖의 물체는 빨간색입니다.
- 왼쪽 위에 `Objects 2`처럼 찾은 물체 수를 표시합니다.

### d2_watch.py — 물체 감시

`d2_object.py`의 기능에 아래 기능을 더했습니다.

| 키 | 동작 |
|---|---|
| `Space` | 지금 화면을 네모와 글자까지 `shot_001.jpg`, `shot_002.jpg`, …로 저장 |
| `u` | 신뢰도 기준값을 0.05 올림 (최대 0.95) |
| `d` | 신뢰도 기준값을 0.05 내림 (최소 0.05) |
| `q` | 끝내기 |

- 화면에 `FPS 29.9`(약 1초마다 갱신)와 `Conf 0.50`(현재 기준값)을 표시합니다.
- 기준값보다 신뢰도가 낮은 탐지는 네모, 물체 수, 경고에서 모두 빠집니다.
- 휴대전화(`cell phone`)가 보이는 동안 화면 위쪽에 큰 글자로 `PHONE!`을 표시합니다.
- 저장한 사진(`shot_*.jpg`)은 `.gitignore`에 들어 있어 저장소에 올라가지 않습니다.

## 구조

`d2_camera.py`의 `run()` 함수가 카메라 열기, 화면 표시, 키 입력, 카메라 해제를 맡습니다.
나머지 프로그램은 프레임 위에 그림을 그리는 함수만 만들어 `run()`에 넘깁니다.

```python
from d2_camera import run

def draw(frame):
    ...  # frame 위에 네모와 글자를 그린다

run("Window", draw)                   # 키 처리가 필요 없을 때
run("Window", draw, on_key=handle)    # q 이외의 키도 처리할 때
```

카메라 번호를 바꾸려면 `d2_camera.py`의 `CAMERA_INDEX`만 고치면 됩니다.

## 사용한 모델

| 파일 | 용도 | 출처 |
|---|---|---|
| `face_detection_yunet_2023mar.onnx` | 얼굴 검출 (YuNet) | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) |
| `yolov8n.pt` | 물체 검출 (YOLOv8n, COCO 80종) | [Ultralytics](https://github.com/ultralytics/ultralytics) |

## 문제 해결

**`launch-ros ... requires pyyaml, which is not installed` 경고가 나올 때**

ROS 2를 `source`한 터미널에서는 가상환경 안의 pip에도 ROS 패키지가 보여서 이 경고가 나옵니다.
`requirements.txt`로 설치하면 PyYAML도 함께 설치되어 경고가 사라집니다.
