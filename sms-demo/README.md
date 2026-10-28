# 노트북에서 15fps 문장 CV 테스트

BiLSTM·TCN·ST-GCN의 정식 GPU 학습 seed42와 모델별 confidence 보정 파일, 공통 질문 판별기를 사용하는 독립 실행 패키지다. 입력은 한 문장이고 출력은 순서 있는 gloss 배열이다. 자연스러운 한국어 문장과 음성 생성은 별도 LLM/TTS 단계다.

**배포 기본 모델은 TCN seed42**다. 저장소의 `ai/config/cv-deployment.json`을 패키지의 기본값에 반영한다. 원래 개발 기준 선택은 BiLSTM이며 변경 이유와 정확도 비교는 `bench_mark_final.md`에 기록했다. 세 모델은 각 실행 파일로 계속 비교할 수 있다.

## 패키지 준비

서버의 `sms_server` 루트에서 15fps 평가 완료 후 실행한다. GitHub에는 모델 가중치와 데이터가 포함되지 않으므로 서버 산출물이 필요하다.

```bash
python sms-demo/prepare_demo.py --output /새/경로/sms-demo
```

생성한 폴더 전체를 노트북으로 복사한다. 원래 폴더는 덮어쓰지 않는다. Python3.10~3.12를 사용한다.

마감용 입력은15fps이지만 모델에는 보간한30fps 시간축을 적용한다. 이는 기존 가중치의 시간 특성에 맞추는 어댑터이며 원본 영상의 누락 프레임을 다시 검출한 것이 아니다. 질문 분류기는 보간 전 얼굴 특징을 사용한다. 현재 질문 Test F1은45.45%이므로 질문 예측을 확정된 문법 정답으로 취급하지 않는다.

```bash
python3 -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python test_tcn.py --sample
python test_bilstm.py --sample
python test_stgcn.py --sample
python test_tcn.py --sample-question
```

Windows에서 python3가 없으면 `py -3.11` 또는 설치된 `python`을 사용한다. `--sample`은 일반 문장 예제이고 `--sample-question`은 질문 예제다. 두 예제 모두 REAL08 개발 데이터이며 새 독립 테스트 사례가 아니다. 정답과 hash는 `model-manifest.json`에 있으며 정답은 추론에 전달하지 않는다. 배포 runtime에는 학습용 scikit-learn이 필요하지 않다.

## 출력 읽기

- `glosses` / `predicted_glosses`: 동일한 최종 gloss 배열. 반복되는 gloss도 발생 순서대로 보존한다.
- `token_confidences`: 각 gloss의 `raw_score`, 보정된 `confidence`, `ctc_emission_span`. 이 구간은 CTC 출력 발생 범위이며 물리적인 단어 시작·종료 시각과 같다는 보장이 없다.
- `confidence` / `sentence_confidence`: 배열 전체의 완전 일치에 대해 별도 보정한 점수. `confidence_scope=sentence_exact_match`다.
- `is_question`: 별도 질문 판별기의 문장 단위 예측. 얼굴 관측이 부족하면 null이다.
- `question_score`, `question_confidence`, `question_status`: 질문 점수, 보정 적용 범위와 판별 가능 상태.
- `status`: `ok`, `needs_review`, `invalid_input`. 낮은 confidence 때문에 gloss를 삭제하거나 LLM으로 추측해 채우지 않는다.

보정은 기존 OpenPose15fps 데이터에서 수행했다. 성공한 예제가 새 사용자·새 문장 조합·새 카메라 환경에서 같은 성능을 보장하지는 않는다. 성능과 한계는 저장소 루트 `bench_mark_final.md`를 따른다.

TCN의 문장 confidence 검토 threshold는 0.99다. 기존 OpenPose Test에서 수락 비율 76.58%, 수락 문장 완전 일치율 99.45%였다. threshold 미달은 `needs_review`로 표시하고 출력 gloss는 보존한다. 이 상태를 음성 출력 전에 어떻게 처리할지는 서비스가 정해야 한다. 토큰 confidence가 높아도 누락/순서 오류까지 해결되지는 않는다. 질문 확률은 별도 값이며 현재 판정 threshold는 약 0.19743이다.

## 웹캠과 동영상

카메라 입력이 필요할 때만 추가 설치한다. OpenCV GUI와 headless 패키지를 섞지 않는 새 가상환경을 권장한다.

```bash
python -m pip install -r requirements-camera.txt
python test_bilstm.py --camera 0
python test_tcn.py --video /path/to/sentence.mp4 --output result.json
python test_stgcn.py --features /path/to/sentence.npz
```

웹캠은 Space로 시작/종료, r로 초기화, q/ESC로 종료한다. 15fps를 목표로 시간에 따라 샘플링하고 실제 도착시간을 보존한다. 장치가 이 속도를 내지 못하면 프레임을 복제하지 않는다. 동영상은 PTS를 우선 사용하고, 신뢰할 수 없는 타임스탬프는 원본 FPS로 추정한다. 미리보기만 반전하고 모델 입력의 좌우는 유지한다. 실행할 때마다 한 문장을 처리한다.

MediaPipe 얼굴 매핑은 OpenPose canonical74의 눈썹 순서와 바깥 입술 윤곽에 맞춘 v2 어댑터를 사용한다. 이번 성능 평가는 OpenPose15fps이며 MediaPipe 재추출 벤치마크는 수행하지 않았다. 사용자 요청으로 웹캠/영상에서도 기존 OpenPose 보정기의 문장·토큰 confidence 및 유효한 질문 점수를 반환한다. `calibration_status=transferred_openpose15_unvalidated`, 질문 상태 `experimental_domain_transfer`로 검증 범위를 표시한다. 미검증 여부만으로 결과를 차단하지 않으며 기존 QA·저신뢰 기준은 유지한다. MediaPipe confidence 검증은 사용자(CV 담당)의 단순 후속 고려사항이다. 얼굴을 못 보면 질문 예측도 null이다.

## 입력과 실행 옵션

기본은 CPU/thread4이다. `--device cpu|cuda|auto`, `--threads`, `--max-frames`, `--list-labels`, `--output`을 지원한다. 기존 결과 파일은 덮어쓰지 않는다. 사용자 checkpoint는 해당 가중치와 hash가 일치하는 `--profile`을 함께 지정한다. 출처를 모르는 checkpoint는 로드하지 않는다.

NPZ는 `float32[T,465]`, prefix `frame_mask`, canonical74/common2d74 버전과 타임스탬프가 필요하다. 기존 약30fps NPZ는 시간으로 샘플링하고 프레임 차분을 다시 계산한다. 완성된 특징 배열을 단순히 절반만 자르지 않는다. 입력 출처를 확인할 수 없으면 확률 보정값을 제공하지 않는다.

`elapsed_seconds`는 입력 처리까지 포함하므로 보고서의 GPU recognition 시간과 다르다. CPU 노트북 속도나 전체 LLM/TTS 통역3초 달성을 보장하는 값이 아니다.
