# 노트북에서 SMS 문장 수어 모델 테스트

Python **3.10~3.12**, CPU 기준이다. 출력은 순서가 있는 `predicted_glosses`이며 한국어 문장 생성 결과가 아니다. **BiLSTM·TCN은 정식 학습 완료**, **ST-GCN은 20문장 진단 모델만 존재**한다. 권장 실행 모델은 TCN seed 42다.

## 준비

이 저장소의 `sms-demo/`는 Git에 보존하는 원본 실행 코드다. 아래 명령은 모델·CV runtime·validation 예제 NPZ를 포함한 별도 폴더를 `aaa/sms-demo`에 만든다. 이 폴더 전체를 노트북으로 복사하면 저장소나 원천 데이터 없이도 실행된다.

```bash
# sms_server 루트에서. 서버에 기존 학습 모델 파일이 있어야 한다.
python3 sms-demo/prepare_demo.py
```

기존 출력 폴더는 덮어쓰지 않는다. 다시 준비할 때는 `--output /다른/새/폴더`를 지정한다. `.pt`·데이터는 원래 Git 추적 대상이 아니므로 GitHub clone만으로 학습 가중치가 생기지 않는다. 원래 서버의 `ai/artifacts/`를 유지해야 한다. 복사한 모델의 SHA-256과 출처는 `model-manifest.json`에서 확인할 수 있다. 외부에서 받은 출처 불명의 checkpoint는 로드하지 않는다.

## 카메라 없이 우선 확인

복사한 `sms-demo` 폴더에서:

```bash
python3 -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell에서는: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python test_tcn.py --sample
python test_bilstm.py --sample
python test_stgcn.py --sample --allow-diagnostic
```

Windows에서 `python3`가 없으면 `py -3.11` 또는 설치된 `python`을 사용한다. 마지막 명령은 **정식 비교 대상이 아닌 ST-GCN 진단 모델 실행**이다. `--allow-diagnostic` 없이 진단 가중치를 사용하면 종료 코드 1로 중단한다. 진단 모델은 20개 train 표본만 학습했으며 sample 예측 품질을 보장하지 않는다. 예제 정답과 sample ID는 `model-manifest.json`의 `sample`에 있다. reference는 모델에 전달하지 않는다.

## 노트북 웹캠으로 직접 시험

```bash
python -m pip install -r requirements-camera.txt
python test_tcn.py
python test_bilstm.py --camera 0
python test_stgcn.py --camera 0 --allow-diagnostic
```

- 카메라 창에 포커스를 두고 **Space로 문장 시작 → 수어 수행 → Space로 문장 종료**한다. 종료 후 한 번 추론하고 터미널에 한글 gloss 배열을 출력한다. 다른 문장은 명령을 다시 실행한다.
- `r`: 초기화, `q`/ESC: 종료. 카메라를 못 찾으면 `--camera 1` 등으로 변경한다. 운영체제에서 카메라 권한을 허용해야 한다.
- 얼굴·양손·어깨를 정면에서 보이게 촬영한다. 화면만 좌우 반전하며 모델 입력은 반전하지 않는다. 프레임당 특징 추출은 최대 30fps로 수행한다.
- OpenCV 화면에는 녹화 상태를 표시하고, 한글 예측은 터미널에서 확인한다. `--list-labels`로 모델이 인식하는 50개 gloss를 볼 수 있다.
- 카메라 설치는 새 가상환경을 사용한다. `opencv-python-headless`와 GUI OpenCV를 같은 환경에 함께 설치하지 않는다. GUI 없는 서버에서는 `--sample` 또는 `--features`를 사용한다.

## 동영상·NPZ·모델 직접 지정

```bash
python test_tcn.py --video /path/to/sentence.mp4 --output result.json
python test_bilstm.py --features /path/to/sentence.npz
python test_stgcn.py --checkpoint /path/to/formal/stgcn/best.pt --video /path/to/sentence.mp4
```

한 동영상은 문장 하나로 처리한다. NPZ는 `features: float32 [T,465]`, prefix time `frame_mask`, `schema_version=canonical74-common2d-v1`, `feature_version=common2d74-v1`을 포함해야 한다. 기존 공통 파이프라인에서 만든 문장 NPZ를 사용한다. 모델별 실행기는 다른 구조의 가중치를 거부한다.

기본 장치는 CPU, thread 4, 최대 1,800프레임이다. `--device auto|cpu|cuda`, `--threads`, `--max-frames`로 조정한다. `auto`는 CUDA가 있으면 CUDA, 아니면 CPU다. Apple Silicon에서도 CPU로 실행할 수 있다. `--output`의 기존 파일은 덮어쓰지 않는다.

모델은 원래 AI Hub OpenPose 특징으로 학습했다. MediaPipe 카메라·영상은 입력 domain이 달라 실제 사용자 성능 검증이 추가로 필요하다. 실행 결과의 `elapsed_seconds`는 해당 실행의 입력 처리도 포함하며, 공식 benchmark latency와 비교할 수 없다. `diagnostic_only` 출력은 학습 완료 모델의 성능이 아니다.
