# BiLSTM 학습 진행 보고서

- 작업 시작일: 2026-10-05 (Asia/Seoul)
- 기준 가이드: `how to train3.md`
- 모델 명칭: BiLSTM-Attention, 2 layers, hidden=256, bidirectional=True
- 목표: AI Hub REAL/WORD 50개 고립 수어의 signer-disjoint benchmark

## 상태 요약

| 단계 | 상태 | 결과 |
|---|---|---|
| 사전 점검 | 완료 | 가이드와 저장소의 기존 AI 코드를 대조함 |
| P0-1 REAL10 복구 | 완료 | 5개 복구 후 metadata/keypoint 양방향 차이 0, 총 5,955 clip |
| P0-2 실제 JSON parser fixture | 완료 | golden fixture 및 parser/crop 테스트 통과 |
| P0-3 overlay 검수 | 부분 완료 | 10개 skeleton overlay 확인; RGB MP4는 데이터 루트에 없어 영상 합성 overlay는 미검증 |
| P1 manifest/split | 완료 | 3,945/1,005/1,005, signer/group overlap 0, class 누락 0 |
| P2 crop/shard | 부분 완료 | E0 T30 및 전체 50-class T45 QA 통과; T15/T30/T60 미생성 |
| B0 10-class overfit gate | 완료 | eval train accuracy 98.18%, macro-F1 0.9819 |
| E1~E4 50-class benchmark | 부분 완료 | T45 seed42 CPU 학습 완료; val macro-F1 0.9711 |
| 독립 test 평가 | 대기 | 선택 완료 전 test split을 사용하지 않음 |
| 웹캠 quick demo | 구현 완료 | MediaPipe→pixel common2d, T45 sliding window, top-3/threshold 표시 |

## 1. 사전 점검

### 데이터

- signer 디렉터리: `REAL01`~`REAL18`, 총 18개.
- 복구 전 keypoint clip 디렉터리: 5,950개, 복구 후 5,955개.
- 누락 항목: `WORD1536 / REAL10 / D,F,L,R,U`, label `붓다`.
- 보관 ZIP 안의 정상 canonical 이름 5개를 복구함. 복구 후 전체 frame JSON은 721,755개.
- 실제 frame JSON은 `people`가 object이며 2D 배열은 `(x,y,confidence)` stride 3, 3D 배열은 `(x,y,z,confidence)` stride 4임을 확인함.
- 실제 형태소 JSON에서 `start`, `end`, `duration`, gloss label을 확인함.

### 기존 코드

- 실제 AI Hub frame directory parser가 없음.
- MediaPipe 인덱스 기반 `mp74-v1`과 3D 좌표를 사용하고 있어 common2d 조건을 충족하지 않음.
- shard 길이가 15프레임으로 고정됨.
- best checkpoint가 `val_accuracy` 기준이고 early stopping 및 독립 test evaluator가 없음.
- 따라서 기존 코드로 정식 학습을 바로 시작하지 않는다는 가이드의 판단이 타당함.

### 실행 환경

- Python 3.10.12.
- `nvidia-smi`가 NVIDIA driver와 통신하지 못해 현재 GPU 사용 불가.
- RAM 15GiB, 가용 약 10GiB; swap 2GiB.
- 디스크 여유 약 136GiB.
- 전역 Python 환경에는 numpy, torch, pytest가 설치되어 있지 않음.

## 2. P0 데이터 복구 및 parser QA

### P0-1 결과

- `WORD1536 / REAL10 / D,F,L,R,U` 5개를 정상 canonical 이름으로 복구함.
- signer 18명, clip 5,955개.
- target metadata sample set - keypoint sample set: 0개.
- keypoint sample set - target metadata sample set: 0개.
- normalized sample ID 중복: 0개.
- 복구용 ZIP 삭제는 안전 승인 없이 수행하지 않았으며 현재 보존되어 있음.

### P0-2 결과

- `canonical74-common2d-v1` 자료구조와 AI Hub OpenPose adapter를 구현함.
- 해부학적 left/right hand 21+21, Face70 eyebrow/lip 20, BODY_25 semantic body 12로 변환함.
- confidence threshold로 mask를 만들며 confidence를 z 좌표로 사용하지 않음.
- `people` object/list/empty, 2D stride 3, 3D stride 4 fixture, numeric frame sort를 검증함.
- `NIA_SL_WORD1536_REAL10_U_D` 같은 잘못된 metadata 이름을 `NIA_SL_WORD1536_REAL10_D`로 semantic normalization함.
- 최종 단위 테스트: 12 passed.

### P0-3 결과와 제한

- D/F/L/R/U 5각도와 `눈`, `쓰러지다`, `숨차다`, `얼굴`, `돕다`를 포함한 10개 clip에서 crop 시작/중간/끝 contact sheet를 생성함.
- anatomical left hand와 BODY_25 left wrist, anatomical right hand와 right wrist 연결이 5각도에서 일관됨을 확인함.
- annotation crop 중간에 실제 수어 동작이 들어가고 시작/끝에는 전이 자세가 포함됨을 확인함.
- 데이터 루트에 MP4가 0개이므로 RGB 영상 위 overlay는 현재 수행할 수 없음. 이 제한은 MediaPipe zero-shot 전 필수 재검증 항목으로 남김.

## 3. P1 manifest와 고정 split

- manifest: 5,955 samples / 50 labels / 68 WORD IDs / 18 signers.
- signer별 수: REAL02 330, REAL09 265, 나머지(복구된 REAL10 포함) 335.
- 각도별 수: D/F/L/R/U 각각 1,191.
- 고정 split:
  - train 3,945: REAL01,02,03,04,07,09,11,12,15,16,17,18.
  - validation 1,005: REAL06,08,10.
  - test 1,005: REAL05,13,14.
- signer overlap 0, utterance_group overlap 0, sample_id 중복 0.
- train/validation/test 모두 50개 class 보유.
- test split은 아직 모델 또는 전처리 선택에 사용하지 않았음.

## 4. P2 통합 smoke 결과

- 실제 `NIA_SL_WORD1102_REAL02_L`을 annotation+4 frame context로 crop: 51 frames.
- common2d feature shape: `[45, 465]`; 유효 frame 45.
- 임시 BiLSTM forward output: `[1, 50]`; NaN/Inf 없음.

### 실제 frame rate 이상과 수정

- 전체 5,955개 clip의 `frame_count / duration`을 검사함.
- 약 27~33fps: 5,750개.
- 약 10fps: 40개.
- 그 밖의 비정상 비율: 165개.
- 최초 E0 build는 `start_sec × 30`이 실제 37~42 frame밖에 없는 REAL02 3개에서 빈 crop을 만들어 실패함.
- annotation 초를 각 clip의 실제 `frame_count / duration` 시간축에 정렬하도록 수정함. 정상 30fps clip에서는 기존 공식과 사실상 동일하고, 불일치 clip에서는 비거나 밀린 crop을 방지함.
- 수정 후 E0 T30 shard: 입력 249, 통과 249, 제외 0, class 누락 0, NaN/Inf 0.
- E0 split: train 165 / validation 42 / test 42. gate 단계에서는 test를 사용하지 않음.

## 5. B0 10-class overfit gate

- 데이터: 첫 10개 응급 gloss, REAL/F, T30, annotation crop+4 frame context.
- 모델: BiLSTM-Attention, 2 layers, hidden=256, bidirectional=True.
- optimizer/loss: AdamW 3e-4, weight decay 1e-4, label smoothing 0.05, inverse-sqrt class weight.
- seed: 42.
- epoch 1: train loss 2.2792, train accuracy 26.67%.
- epoch 8: train loss 0.6440, train accuracy 95.15%.
- epoch 11: train loss 0.4143, online train accuracy 97.58%, validation macro-F1 0.9864.
- 마지막 checkpoint eval: train loss 0.1111, accuracy 98.18%, macro-F1 0.9819.
- 10개 class별 train F1 범위: 0.9565~1.0000; 한 class collapse 없음.
- class별 수동 표본 10개에서 truth/prediction이 모두 일치함.
- 판정: `train accuracy ≥ 95%`, loss 감소, collapse 없음, label mapping 표본 일치 조건을 모두 만족하여 **B0 통과**.

best checkpoint는 validation macro-F1로 저장했으며, gate의 train overfit 확인에는 epoch 11의 `last.pt`를 별도로 사용함.

## 6. GPU 조건 재확인

- 물리 장치: NVIDIA TITAN Xp 2개가 PCIe와 `/proc/driver/nvidia`에 보임.
- kernel module: NVIDIA 580.178.04가 로드됨.
- 실행 환경에는 `/dev/nvidia*` device가 노출되지 않아 `nvidia-smi`가 실패함.
- 현재 컨테이너는 `no new privileges`로 device node를 만들거나 sudo로 복구할 수 없음.
- 설치한 학습 환경은 불필요한 CUDA 패키지를 제외한 PyTorch 2.9.1 CPU build임.
- 따라서 T15/T30/T45/T60 × 3 seeds의 정식 GPU benchmark는 이 실행 환경에서 수행할 수 없으며, CPU 단일 후보 학습과 전처리 QA를 우선 진행함.

## 7. 50-class T45 seed42 CPU 학습

### 전체 shard QA

- 입력/통과/제외: 5,955 / 5,955 / 0.
- split: train 3,945 / validation 1,005 / test 1,005.
- target frames 45, feature dimension 465.
- D/F/L/R/U 각각 1,191개.
- left/right hand landmark valid ratio 평균: 각각 0.93445.
- NaN/Inf: 0.
- 모든 split의 class 누락: 0.
- 실효 fps 27~33 밖: 205개, 그중 20fps 미만 40개. 모든 crop은 실제 frame count/duration 시간축으로 정렬함.

### 학습 설정

- 데이터: REAL/5-angle 50 gloss, annotation crop+4 frame context, T45.
- 모델: BiLSTM-Attention, 2 layers, hidden=256, bidirectional=True, dropout=0.3.
- AdamW, lr 3e-4, weight decay 1e-4, cosine scheduler.
- CrossEntropy label smoothing 0.05 + inverse-sqrt class weight.
- gradient clip 1.0, batch size 128, 최대 60 epochs, seed 42.
- train augmentation: coordinate jitter, sparse frame drop, 짧은 연속 frame dropout. 좌우 flip은 사용하지 않음.
- checkpoint: validation macro-F1.

### 학습 결과

- epoch 1: train loss 4.0271, train accuracy 2.43%, validation macro-F1 0.0538.
- epoch 23: validation macro-F1 0.8131.
- epoch 37: validation macro-F1 0.9139로 초기 0.90 기준 통과.
- best epoch 56: validation loss 0.2016, accuracy 96.52%, macro precision 0.9720, macro recall 0.9727, macro-F1 0.9711.
- epoch 60 종료: train loss 0.5190, online train accuracy 98.61%, validation macro-F1 0.9692.
- validation ECE: 0.1035.
- validation batch=1 CPU latency: p50 5.66ms, p95 6.46ms; peak process RSS 약 553.5MiB.

### 세부 검증

- signer macro-F1: REAL06 0.9756 / REAL08 0.9641 / REAL10 0.9746.
- angle macro-F1: D 0.9664 / F 0.9783 / L 0.9761 / R 0.9610 / U 0.9716.
- angle 최대 편차: 약 1.73%p로 초기 기준 10%p 이내.
- class recall은 49/50개가 0.80 이상.
- `팔` recall 0.6667, F1 0.7143으로 유일하게 class recall 기준을 통과하지 못함.
- `왼쪽` F1 0.8125, `가능` F1 0.8696, `불가능` F1 0.8772도 우선 confusion 분석 대상임.

### 판정

- 단일 T45/seed42 validation 기준으로 macro-F1 수용 기준과 angle 편차 기준은 통과함.
- `팔` recall 기준 실패 때문에 모든 class 수용 조건은 미통과임.
- T15/T30/T60과 seed 123/2026이 없으므로 T45를 최종 frame 길이 또는 공식 benchmark로 확정하지 않음.
- test signer는 frame 길이와 seed 선택이 끝나기 전이므로 **평가하지 않았음**.
- unknown/background 데이터가 아직 없어 51-class, FAR/FRR, word spotting 평가는 수행하지 않음.

### 산출물

- manifest: `/home/modeep/aaa/sms-data/manifests/real50.csv`.
- split manifest: `/home/modeep/aaa/sms-data/manifests/real50.split.csv`.
- fixed split: `/home/modeep/aaa/sms-data/manifests/split-v1.json`.
- E0 shard: `/home/modeep/aaa/sms-data/derived/common2d-e0-t30-v2`.
- 50-class T45 shard: `/home/modeep/aaa/sms-data/derived/common2d-t45-v2`.
- B0 run: `/home/modeep/aaa/sms-data/runs/bilstm-e0-t30-seed42`.
- 50-class run: `/home/modeep/aaa/sms-data/runs/bilstm-common2d-t45-seed42-cpu-v2`.
- selected checkpoint: 위 run의 `best.pt` (약 37MiB).
- validation report: 위 run의 `val/metrics.json`, `per_class.csv`, `per_signer.csv`, `per_angle.csv`, `per_word_id.csv`, `confusion_matrix.csv/png`, `calibration.json`, `latency.json`.

참고: `common2d-e0-t30`은 30fps 고정 가정의 실패 기록이고, `bilstm-common2d-t45-seed42-cpu`는 NPZ 반복 압축 해제 성능 문제를 발견해 첫 epoch 전에 중단한 run이다. 실제 결과에는 `-v2` 산출물만 사용한다.

## 8. 현재 완료 범위와 다음 gate

- 완료: REAL10 복구, 실제 AI Hub adapter, common2d schema, annotation crop, manifest, fixed split, T45 shard, B0 gate, T45 seed42 학습, validation 상세 평가.
- 미완료: RGB MP4 overlay, T15/T30/T60 전체 shard/학습, seed 123/2026, 최종 test 1회, unknown/background 51-class, MediaPipe zero-shot/fine-tune, streaming/ONNX 검증.
- 다음 올바른 순서: GPU device 전달 → T15/T30/T45/T60 × seeds 42/123/2026 → validation으로 frame 길이 확정 → 확정 protocol의 test 1회 → unknown/background.

## 9. 웹캠 quick demo

- `cv_pipeline.webcam_demo` 실행기를 추가함.
- checkpoint의 target frame/feature dimension/label map을 자동으로 사용함.
- MediaPipe normalized xy에 실제 frame width/height를 곱해 AI Hub와 같은 pixel-equivalent 입력으로 만든 뒤 공통 shoulder normalization을 적용함.
- 모델 입력은 좌우 반전하지 않고 화면 표시만 mirror 처리함.
- T45 window, 기본 5-frame hop, 최근 3회 label 다수결, top-3와 inference 시간을 표시함.
- 기본 confidence threshold 0.80 미만은 `UNCERTAIN`으로 표시함.
- `q`/ESC 종료, `r` temporal window 초기화.
- 이는 unknown/background가 없는 임시 데모이므로 `UNCERTAIN`도 open-set reject 성능을 보장하지 않음.

## 판정 원칙

- 각 단계는 자동 검사 결과와 생성 산출물을 확인한 뒤에만 완료로 바꾼다.
- parser/crop/split gate가 실패하면 모델 크기를 조정하지 않고 데이터 파이프라인부터 수정한다.
- validation은 모델·프레임 길이·checkpoint 선택에만 사용하고 test는 최종 선택 뒤 한 번만 평가한다.
- GPU가 복구되지 않으면 CPU smoke/overfit 결과와 정식 benchmark 미실행 사유를 분리해서 기록한다.
