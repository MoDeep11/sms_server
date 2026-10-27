# 노트북에서 SMS 정식 문장 모델 테스트

BiLSTM·TCN·ST-GCN의 3-seed 학습·벤치마크 완료 후 정식 seed42를 사용하는 데모다. 새 기본 모델 선택 근거는 저장소의 bench_mark.md를 확인한다. 출력은 predicted_glosses 배열이며 자유 한국어 문장 생성이 아니다.

## 준비와 예제

서버 sms_server 루트에서 `python sms-demo/prepare_demo.py --output /새/폴더`로 모델·runtime·validation NPZ가 포함된 폴더를 만든다. GitHub clone만으로 가중치가 생기지 않으므로 원래 ai/artifacts 자료가 필요하다. 기존 출력 폴더는 덮어쓰지 않는다. 준비된 폴더 전체를 노트북으로 복사한다. Python3.10~3.12를 사용한다.

```bash
python3 -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python test_bilstm.py --sample
python test_tcn.py --sample
python test_stgcn.py --sample
```

Windows에서 python3가 없으면 py -3.11 또는 설치된 python을 사용한다. sample ID·reference·모델 SHA-256은 model-manifest.json에 있다. reference는 추론 입력으로 전달하지 않는다. 정식 ST-GCN에는 --allow-diagnostic이 필요하지 않다. 과거 진단 checkpoint를 직접 지정할 때만 해당 플래그를 명시해야 한다.

## 노트북 카메라·동영상

```bash
python -m pip install -r requirements-camera.txt
python test_stgcn.py --camera 0
python test_tcn.py --video /path/to/sentence.mp4 --output result.json
python test_bilstm.py --features /path/to/sentence.npz
```

카메라 창에서 Space로 문장 시작/종료, r로 초기화, q/ESC로 종료한다. 종료 후 한 번 인식하고 한글 gloss는 터미널에 출력한다. 다음 문장은 명령을 다시 실행한다. 카메라가 없으면 --camera 1 등을 시도하고 운영체제 카메라 권한을 허용한다. 얼굴·양손·어깨를 정면에서 보이게 촬영한다. 미리보기만 좌우 반전하며 모델 입력은 반전하지 않는다.

카메라는 새 가상환경의 GUI OpenCV/MediaPipe Holistic을 사용한다. opencv-python-headless와 GUI OpenCV를 혼합하지 않는다. 서버에서는 --sample/--features로 확인한다. NPZ는 float32[T,465], prefix frame_mask, canonical74-common2d-v1/common2d74-v1 버전 계약을 사용한다. 한 영상은 한 문장이다.

기본 CPU/thread4/max1,800프레임이며 --device auto|cpu|cuda, --threads, --max-frames, --checkpoint를 지원한다. --list-labels로 50gloss를 본다. 기존 --output 파일은 덮어쓰지 않는다. 모델은 OpenPose로 학습했으므로 실제 MediaPipe domain과 신규 사용자 일반화는 별도 검증해야 한다. elapsed_seconds는 입력 처리도 포함해 공식 recognition latency와 비교할 수 없다. 출처를 모르는 checkpoint는 로드하지 않는다.
