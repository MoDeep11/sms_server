# SMS native 15fps 수어 인식

현재 연동 기본 모델은 **TCN seed123, MediaPipe·DWPose 공동 학습**이다. REAL08의 3seed 평균 다중 글로스 WER로 구성을 고르고 그 안에서 최저 WER seed를 선택했다. REAL17의 MediaPipe 입력에서 문장 완전 일치율 **97.94%**, Macro-F1 **99.40%**, WER **0.62%**다. 이 구성의 3seed 문장 완전 일치율은 **97.80% ± 0.34pp**다.

가중치 [best.pt 다운로드](https://github.com/MoDeep11/sms_server/releases/download/native15-handoff-20261118-cd4e27b2c00b/best.pt) 후 checkpoints/best.pt에 저장한다. [Release](https://github.com/MoDeep11/sms_server/releases/tag/native15-handoff-20261118-cd4e27b2c00b)에 매칭된 보정·어휘와 SHA256SUMS도 제공한다.

MediaPipe와 DWPose에서 직접 15fps로 재추출한 키포인트로 문장 글로스를 인식한다. TCN·BiLSTM·ST-GCN은 기존 SMS의 인코더를 공유하고, 공동 학습은 문장 CTC와 응급 단어 분류 및 질문·약한 unknown 감독을 함께 사용한다.

## 설치와 추론

저장소 루트에서 Python 3.10~3.12 환경을 준비한다.

```bash
python -m pip install -r ai/requirements-cv-dev.txt
export PYTHONPATH="$PWD/ai/src:$PWD/ai${PYTHONPATH:+:$PYTHONPATH}"

python -m sign_recognition.inference --landmarks /path/to/landmarks.npz --device cpu
python -m cv_pipeline.cv_service --bind 127.0.0.1:50052 --device cpu
```

체크포인트는 별도 Release 자산에서 받아 이 디렉터리의 `checkpoints/best.pt`에 둔다. Release 주소와 SHA256은 [선정 기록](results/selection.json)에 있다. `inference_profile.json`은 해당 체크포인트 및 MediaPipe 입력 전용이다. 서버 시작 시 해시와 state dict를 확인한다. Compose 배포에서는 두 파일을 CV 이미지에 포함하므로 모델 변경 후 이미지를 다시 빌드한다.

Compose의 CV 이미지는 실제 GPU 배포용으로 PyTorch 2.9.1+cu126과 `--device cuda`를 사용하며 `gpus: all`로 실행한다. CPU에서 수동 검증하려면 Compose 밖에서 명령을 덮어써 `--device cpu`로 실행한다.

실제 MP4에서 JPEG를 전송하는 검사는 저장소 루트에서 실행한다.

```bash
python ai/scripts/smoke_cv_service.py --video /path/to/sentence.mp4 --output /tmp/native15-smoke.json
```

이 검사는 로컬 gRPC의 START·JPEG·15fps 추출·preview·FLUSH·최종 결과·질문 비활성 경로를 실행한다. backend에서 사용할 요청과 응답은 [공통 CV 계약](../../contracts/README.md)에 있다.

## Landmark 입력

`preprocessing.py`는 기존 SMS의 canonical74와 전처리를 재사용한다. NPZ 입력은 다음 중 하나다.

| 키 | 형식 |
|---|---|
| `xy` | float32 [T,74,2], 픽셀 좌표. 왼손 21, 오른손 21, 얼굴 20, 몸 12 순서 |
| `landmark_mask` | [T,74], 관측 1·미관측 0 |
| `timestamp_sec` | 선택 사항 [T], 증가하는 15fps 관측 시각 |
| `features` | 전처리된 입력을 사용할 경우 float32 [T,465] |
| `frame_mask` | features의 선택 사항 [T], 유효한 prefix와 뒤쪽 패딩 |

Raw MediaPipe 정규화 좌표를 사용할 때는 이미지의 가로·세로를 곱해 픽셀 좌표로 만들고 `mediapipe-canonical74-v2`로 매핑한다. 손의 좌우와 관측 마스크를 보존한다. 전체 문장 단위로 입력하며 입력 한 프레임은 모델 한 프레임이다. CLI는 JSON의 `glosses`에 순서 있는 문자열 배열을 반환한다.

모델의 CTC 어휘는 `vocabulary.json`의 50개이며 blank=0이다. 응급 50개는 별도 단어 헤드의 감독 어휘다. 두 과제 목록은 병원·불가능이 겹쳐 고유 표기가 98개다. 문장 헤드의 실제 지원 어휘와 단어 헤드 어휘는 각각 보존한다.

`confidence`는 REAL06에서 문장 완전 일치 여부로 보정한 확률이며 관절 관측 점수와 구분한다. `is_question`은 얼굴 관측과 유효 보정이 있을 때 반환한다. 미관측·비활성 질문은 null이며 protobuf optional 필드는 미설정이다. unknown 감독은 글로스 사이의 약한 라벨 공백을 사용한 실험이다. 자연 카메라 환경, 새로운 문장 순서와 검수된 무의미 동작에 대한 후속 평가는 계속 필요하다.

## 세 구조와 3개 seed 비교

[benchmark.csv](results/benchmark.csv)는 같은 REAL17 Test, seed 42·123·2026, 각 최대 6epoch 결과다. MediaPipe 단독 문장 모델 세 구조와 두 추출기 공동 학습 TCN을 함께 기록한다. REAL01~16 중 REAL06·08을 제외한 촬영자가 Train, REAL06은 보정, REAL08은 체크포인트·threshold 선택이다. 모든 각도·추출본은 같은 촬영자 분할을 따른다. 문장 3,015편은 603개 촬영 묶음의 다섯 각도다.

모델 선정 기준과 구조별 평균·표준편차, 선택 checkpoint의 hash와 한계는 [selection.json](results/selection.json)에 기록한다. 구성은 REAL08 다중 글로스 WER·전체 WER의 3seed 평균으로 선택하고, 그 구성 안에서 REAL08 점수가 가장 좋은 seed의 체크포인트를 사용한다. 이전 seed42의 Test는 이미 공개된 자료이므로, 이번 비교는 같은 Test를 재사용한 평가다.

CSV의 `p95_latency_ms`는 RTX 2080 Ti FP32 batch 1에서 준비된 특징의 전송·추론·디코딩 시간이다. JPEG 전송·MediaPipe 추출·backend·LLM·TTS 전체 응답 시간은 실제 연동 검사에서 각각 측정한다. 모델 크기는 checkpoint의 실제 바이트와 활성 파라미터를 기록한다.

## 재학습과 평가

휴대용 JSONL manifest는 각 영상에 `sample_id`, `signer_id`, `angle`, `source`(mediapipe/dwpose), `glosses` 배열, `landmarks` NPZ 경로를 담는다. 경로는 manifest 기준 상대 경로나 절대 경로다. 동일한 영상의 두 출처는 같은 `sample_uid`를 사용한다. 이미 검증한 캐시가 있으면 `cache`(features.npy·aux.npy 디렉터리), `start`, `end`, `frames`를 쓸 수 있다.

```json
{"sample_id":"NIA_SL_SEN0005_REAL01_F","sample_uid":"aihub103/sentence/NIA_SL_SEN0005_REAL01_F","signer_id":"REAL01","angle":"F","source":"mediapipe","glosses":["여기"],"landmarks":"features/REAL01/example.npz","question":-1}
```

기존 A·C를 직접 연결하려면 manifest의 `landmarks`에 A NPZ, `auxiliary`에 C NPZ 경로를 지정한다. A/C 해시와 시각을 확인하고 관측 점수·약한 unknown·질문 정답을 읽는다.

학습용 NPZ에는 `unknown_weak_target` [T](-1 미확정, 0·1 약한 감독), `quality` [T](관측값 0~1)를 추가할 수 있다. 질문 감독은 manifest의 `question`(-1 미확정, 0·1 태그 정답)이다. 얼굴이 미관측인 표본에는 -1을 사용한다. 고립 단어 manifest는 실제 한 글로스씩 사용하며 `training/emergency_vocabulary.json`과 맞춘다. npy 캐시는 원천과 라벨·해시 검증을 끝낸 뒤 제공한다.

```bash
python -m sign_recognition.training.train --model tcn --sentence-manifest /data/sentence.jsonl --output /data/native15
python -m sign_recognition.training.train --model bilstm --sentence-manifest /data/sentence.jsonl --output /data/native15
python -m sign_recognition.training.train --model stgcn --sentence-manifest /data/sentence.jsonl --output /data/native15
python -m sign_recognition.training.train --model tcn --joint --sentence-manifest /data/sentence.jsonl --word-manifest /data/word.jsonl --output /data/native15
python -m sign_recognition.training.evaluate --checkpoint /data/native15/models/tcn-sentence-seed42/best.pt --sentence-manifest /data/sentence.jsonl --output /data/evaluation
```

기본 seed는 42·123·2026이며 `--seed`로 한 개만 실행할 수 있다. 학습·입력·어휘 identity가 같으면 같은 output에서 이어 학습한다. epoch·학습 조건을 바꾸는 후속 실험은 새 output을 쓴다. 원시 데이터·체크포인트·특징 캐시는 Git에서 제외한다.

## MLflow 실험 추적 (선택)

`training.train`(→ `engine.run_training`) 학습은 환경변수로 켤 때만 MLflow에 기록한다. 끄면(기본값) mlflow를 import하지 않으며 학습 동작은 변하지 않는다. 서버 연결·기록이 실패하면 경고 한 번을 남기고 그 학습에서만 추적을 끈다. 학습과 체크포인트에는 영향이 없다.

```bash
pip install -r requirements-mlflow.txt   # mlflow-skinny(클라이언트만). 전체 mlflow는 numpy 2용 pyarrow를 끌어와 numpy 1.26 학습 환경의 sklearn import를 깨뜨린다
export MLFLOW_TRACKING_ENABLED=true
export MLFLOW_TRACKING_URI=http://127.0.0.1:5001   # 학습을 실행하는 머신 기준 주소
export MLFLOW_EXPERIMENT_NAME=sms-sign-recognition
export SMS_MLFLOW_LOG_CHECKPOINT=false            # true면 best.pt도 업로드(SHA256 일치 시)
python -m sign_recognition.training.train --model tcn --sentence-manifest /data/sentence.jsonl --output /data/native15
```

**GPU 서버 주의:** `127.0.0.1`은 학습을 실행하는 머신 자신이다. GPU 서버에서 학습하면서 노트북의 서버(:5001)에 기록하려면 노트북에서 `ssh -R 5001:127.0.0.1:5001 <gpu-server>`로 역방향 터널을 열거나, GPU 서버에서 접근할 수 있는 주소를 지정한다. 아티팩트는 MLflow 서버가 artifact 프록시(`mlflow server`의 기본 `--serve-artifacts`)로 동작해야 원격에서 업로드된다.

| 구분 | 기록 내용 |
|---|---|
| Params | config 전체(`architecture`, `id`, `seed`, `task`, `epochs`, `lr`, `weight_decay`, `batch_size`, `fps`, `mixture`, manifest/recipe/code SHA256 등), 실제 모델 인자 `model_args.*`, `optimizer.*`, `train.batch_size`(엔진 상수), `device`, `env.*`(torch·CUDA·GPU), `data.*`(identity, 표본 수, 학습/평가 source, 학습 signer) |
| Epoch metrics (step=epoch) | `train_loss`, `val_wer`, `val_multi_wer`, `val_exact_match`(REAL08 selection), `epoch_wall_sec`, `peak_vram_bytes`(CUDA), `word_train_loss`(공동 학습) |
| 최종 metrics | `best_epoch`, `best_val_*`, `epochs_completed`, `model_parameter_count`, `checkpoint_bytes`, `final/selection/<source>/*`(검증), `final/test/<source>/*`·`final/partial_test/<source>/*`(테스트: `wer`, `exact_match`, `multi_wer`, `token_macro_f1`, `batch1_p50/p95_ms`, `n`), `final/word_test/<source>/accuracy·macro_f1` |
| Tags / Artifacts | `sms.identity`, `sms.config_id`, `sms.checkpoint_sha256`, `sms.device` / `run/config.json`, `run/history.json`, `run/result.json`, (선택) `checkpoints/best.pt` |

Run은 태그 `sms.identity`(엔진 identity hash)로 찾는다. `last.pt`에서 재개하면 같은 Run을 다시 쓰고, 서버에 없는 epoch만 기록한다. 학습이 예외로 끝나면 Run은 `FAILED`(중단 시 `KILLED`)가 되고, 재개하면 다시 `RUNNING`이 된다. `result.json`이 이미 있는 실험을 다시 실행하면 누락된 epoch·최종 결과·artifact만 채운다(중복 없음). 서버 장애 동안 학습한 결과는 JSON만으로 나중에 동기화할 수 있다(torch 불필요).

```bash
python -m sign_recognition.training.mlflow_tracking sync /data/native15/models/tcn-sentence-seed42 [...]
```

### GPU 캠페인 결과 가져오기 (TCN·BiLSTM)

`scripts/run_tcn_gpu_campaign.py`·`run_bilstm_gpu_campaign.py`는 이 엔진이 아니라 `cv_pipeline.train_sequence`로 학습하고, 실행할 때마다 그 소스와 runtime의 SHA256을 동결 기록과 대조한다. 그래서 캠페인 코드는 수정하지 않고, 캠페인이 이미 만든 JSON만 **읽어서** 올린다. 캠페인 디렉터리에는 아무것도 쓰지 않는다.

```bash
MLFLOW_TRACKING_ENABLED=true MLFLOW_TRACKING_URI=http://127.0.0.1:5001 \
  python -m sign_recognition.training.mlflow_campaign ai/artifacts/sentence-tcn-gpu-benchmark-v1 ai/artifacts/sentence-bilstm-gpu-benchmark-v1
# 일부만: --model tcn --seed 42
```

| 원본 | MLflow |
|---|---|
| `runs/<model>/seed-<n>/config.json`, `environment.json` | Params(학습 인자 전체, `model_args.*`, `data.feature_set_sha256.*`, `env.*`, `campaign`), 태그 `sms.trainer=cv_pipeline.train_sequence` |
| `history.json` | `train_loss`, `val_loss`, `val_wer`, `val_multi_wer`, `val_exact_match`, `val_token_macro_f1`, `val_multi_token_macro_f1`, `epoch_wall_sec` (step=epoch, 엔진과 같은 이름) |
| `reports/summary.json` (캠페인이 검증한 행) | `best_epoch`, `epochs_completed`, `model_parameter_count`, `checkpoint_bytes`, `final/val/<scope>/*`, `final/test/<scope>/*` (scope=`closed_all`·`closed_multi`·`closed_single`; `wer`·`exact_match`·`token_macro_f1`), `final/latency/{model_only,recognition}_p95_ms`(3 process 중앙값), `final/size/*` |
| artifacts | `run/config.json`·`history.json`·`environment.json`, `campaign/summary.json`·`contract.json`, (선택) `checkpoints/best.pt` — summary의 SHA256과 일치할 때만 |

Run identity는 `config.json`에서 `output`·`resume`을 뺀 값의 해시다. 같은 결과를 다른 경로로 복사해 가져와도 같은 Run이 되고, CPU 기준 결과(`device_resolved=cpu`)와는 구분된다. `summary.json`이 없으면(진행 중) epoch와 params만 올리고 Run은 `RUNNING`(캠페인 `failed`면 `FAILED`)으로 두며, 나중에 다시 실행하면 최종 결과만 이어서 채운다. `runs/diagnostic-*`(과적합 진단)는 정식 결과가 아니므로 가져오지 않는다. `run_cv15_campaign.py`는 신경망을 학습하지 않는다.

## 코드 구성

`models/`는 SMS의 기존 BiLSTM·TCN·ST-GCN 인코더와 공동 학습 헤드를 연결한다. `training/`은 manifest 준비·학습·REAL06 보정·REAL08 선택·REAL17 평가를 제공한다. `preprocessing.py`, `inference.py`는 오프라인 Landmark 입력과 기존 CV 서비스에서 공유한다. `checkpoints/`에는 Git으로 `.gitkeep`만 공유하고 가중치는 Release 자산으로 전달한다.

3seed 결과를 모두 준비한 뒤 CSV와 선정 자산을 생성한다.

```bash
python -m sign_recognition.training.export_results --runs /data/native15 --package ai/sign_recognition
```
