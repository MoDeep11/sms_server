# ST-GCN CPU → TITAN Xp 전환

사용자 요청에 따라 seed42는 CPU에서 끝내고, seed123과 seed2026은 호환성 검증 후 GPU에서 학습한다. 기존 CPU 환경과 모델 소스, 데이터 및 학습·평가 계약을 유지한다.

## 복구와 보존

- 기존 CPU 서비스가 2026-10-26 08:39 KST 시스템 OOM으로 종료됐다. epoch23의 미저장 진행분은 복구할 수 없고 epoch22의 last.pt에서 CPU로 재개했다.
- 변경 전 모델 60개 hash를 `ai/config/stgcn-gpu-preservation-20261026.json`에 기록하고 `a932f91`로 먼저 커밋했다. seed42 당시 best/last·설정·history도 `ai/artifacts/sentence-stgcn-benchmark-v2/preservation/before-gpu-transition-epoch22`에 복사했다.
- 전체 feature RAM 캐시를 데이터셋당 128개로 제한한다. 캐시에서 빠진 입력은 기존 loader의 NPZ/receipt/hash 검사를 거쳐 다시 읽는다. 값·표본·순서·batch size·loss·optimizer를 변경하지 않는다. CPU convolution primitive 캐시도 제한한다.
- CPU의 best/last, optimizer/RNG, config/history 저장이 끝난 후 `preservation/cpu-seed42-completed`에 별도 복사하고 hash를 확인해야 GPU 학습을 허용한다.

## 학습 장치와 조건

| Seed | 학습 장치 | 초기값 |
|---|---|---|
| 42 | 기존 `.venv` CPU | epoch22의 optimizer/RNG 포함 재개 |
| 123 | TITAN Xp 물리 GPU0 | scratch |
| 2026 | TITAN Xp 물리 GPU1 | scratch |

두 GPU에서 seed별 학습을 순차 실행한다. 각 프로세스에는 해당 GPU 한 장만 보인다. FP32, batch16, 최대60epoch/patience10, dropout0.3, AdamW lr3e-4/wd1e-4와 기존 validation 선택 규칙을 유지한다. GPU 진단·seed42 가중치는 다른 정식 seed 초기값으로 사용하지 않는다.

CPU/GPU의 수치 차이가 있으므로 동일 seed의 CPU 학습과 GPU 학습이 완전히 같은 궤적을 보장하지 않는다. 최종 품질·export·모델 크기·추론 지연은 기존 CPU 환경에서 평가하므로 기존 BiLSTM/TCN의 CPU latency와 비교할 수 있다. 서로 다른 학습 장치의 training_seconds는 동일 장치 속도 비교가 아니다.

TITAN Xp는 Pascal 계열이다. PyTorch의 CUDA 12.8/12.9 빌드에서는 Pascal 지원이 제거되어 CUDA 12.6 빌드를 고정했다. [PyTorch 공식 지원 안내](https://dev-discuss.pytorch.org/t/cuda-toolkit-version-and-architecture-support-update-maxwell-and-pascal-architecture-support-removed-in-cuda-12-8-and-12-9-builds/3128)

## 호환성 gate

별도 환경 `ai/.venv-gpu`, PyTorch `2.9.1+cu126`, NumPy `1.26.4`를 사용한다. 기존 CPU 환경을 교체하지 않는다. 설치 정의는 `ai/config/stgcn-gpu-runtime-requirements.txt`다.

`ai/scripts/verify_stgcn_gpu.py`가 test 데이터에 접근하지 않고 각 GPU에서 다음을 검사한다.

1. 실제 train 문장 4개의 CPU/GPU logits·CTC loss 오차 및 greedy gloss 배열 일치.
2. 실제 최장 train 입력을 사용한 `[16,338,465]` 배치 forward·CTC backward·gradient clipping·AdamW step. 유한값과 실제 parameter 갱신, VRAM peak 기록.
3. model·optimizer·RNG 저장 후 다음 step의 재실행 결과 일치. CPU runtime에서 GPU checkpoint 로드.
4. 정식 학습과 같은 실행 코드 및 GPU 한 장만 보이는 환경으로 train20 진단 2epoch 실행, 완료 checkpoint 재개 확인.

모든 검사 후에만 `protocol/gpu-compatibility.json`의 `passed=true`를 원자적으로 기록한다. 이 기록이 없으면 seed123 단계에서 대기하며, 실패·소스 불일치가 있으면 GPU 학습을 시작하지 않는다. 진단 산출물은 `compatibility/`에 보존한다. 이 검사는 모델 품질 벤치마크가 아니다.

## 실행과 기록

- 실행기: `ai/scripts/run_sentence_stgcn_gpu_campaign.py`
- 실제 학습 wrapper: `ai/scripts/stgcn_training_runtime.py` → 변경하지 않은 `cv_pipeline.train_sequence`
- 서비스: `sms-stgcn-gpu-transition-20261026.service`
- 기존 CPU 실행기는 변경하지 않는다. 기존 `protocol/common-contract.json`도 수정하지 않는다.
- 전환 장치·실행 환경·추가 코드 hash: `protocol/training-hardware-transition.json`
- 상태: `protocol/status.json`; 학습 로그: `reports/train-{seed}.log`
- 10분 완료 점검도 새 서비스로 연결했다. 기존 선택 정책과 armed 시각을 보존하고 모니터 상태에 설정 변경 근거를 추가했다.

## 2026-10-26 09:41 KST 실행 상태

- seed42는 CPU에서 epoch23을 저장하고 epoch24를 진행 중이다. epoch23 multi val Macro F1=0.8652638945, WER=0.1046267087이다. test 결과가 아니다.
- CPU 복구 서비스의 메모리 사용은 약 5GB로 확인했다. 기존 source/common contract 및 추가 runner/runtime hash가 모두 일치한다.
- CPU 회귀 테스트 **136개 통과**. 여기에는 캐시 제거 후 실제 feature 재로딩 일치, 변조 feature 거부, CPU 완료 백업 변조 탐지, 미완료 GPU gate 거부 및 다운로드 이어받기/해시 검증이 포함된다.
- **GPU 호환성 실측은 아직 미완료**다. 패키지 다운로드 중 DNS/전송 시간 초과가 반복되어 별도 `sms-stgcn-gpu-prepare-20261026.service`에서 부분 이어받기를 계속한다. 단순 실행 확인을 ST-GCN CUDA 학습 검증 통과로 간주하지 않는다.
- 준비 코드 `ai/scripts/prepare_stgcn_gpu.py`는 공식 PyPI SHA-256과 보존한 PyTorch CUDA wheel SHA-256을 확인하고, 별도 환경 설치 → pip check → 양쪽 카드의 실제 학습/재개 검증을 자동 실행한다. 실패하면 gate를 만들지 않아 정식 GPU 학습이 허용되지 않는다.
- 준비 상태는 `protocol/gpu-preparation-status.json`, 상세 로그는 `reports/gpu-prepare-service.log`다. 완료 시 실제 검증 결과는 `protocol/gpu-compatibility.json`, 설치 목록은 `protocol/gpu-runtime-freeze.txt`에 남긴다.
- CPU seed42가 먼저 끝나면 완료 가중치를 백업한 후 GPU gate를 기다린다. GPU 준비가 먼저 끝나더라도 seed42 완료 전에 다른 정식 seed를 시작하지 않는다.

실측 증거가 생성된 뒤 최종 학습/벤치마크 보고서에 반영한다. 이 문서는 전환 설계와 위 시점의 실행 상태이며, GPU 검증이나 최종 benchmark 완료 보고서가 아니다.

## 2026-10-26 10:42 KST: GPU 호환성 검증 완료

- CUDA 패키지 다운로드·해시 검증·별도 환경 설치 및 `pip check`를 완료했다. Requirements 파일의 index 옵션이 로컬 설치에서 재다운로드를 유발한 문제를 `8532ae9`에서 수정했다. 이후 설치는 검증된 로컬 wheel만 사용했다.
- PyTorch **2.9.1+cu126**, CUDA **12.6**, cuDNN **9.10.2**에서 **두 TITAN Xp(sm61) 모두 통과**했다.
- 실제 train 문장 4개의 CPU/GPU logits 최대 절대 오차는 양쪽 카드 모두 **3.8146973e-5**였고 greedy gloss 배열이 일치했다.
- 실제 최장 train 입력의 `[16,338,465]` 배치에서 CTC 역전파·gradient clipping·AdamW 갱신이 정상이며 GPU 최대 할당 메모리는 각 **4,468,790,784 bytes(약 4.16 GiB)**였다.
- 최대 길이 단일 학습 step은 GPU0 **0.703초**, GPU1 **0.478초**였다. 소수의 호환성 시험 값이며 epoch 시간이나 최종 inference latency benchmark가 아니다.
- optimizer/RNG 저장 후 다음 step을 재실행한 결과가 허용 오차 내에서 일치했다. GPU checkpoint를 기존 CPU용 PyTorch에서 로드하는 것도 통과했다.
- 정식 실행과 같은 wrapper 및 GPU 한 장만 보이는 설정으로 각 카드에서 train20 진단을 2epoch 수행하고 완료 checkpoint 재개를 확인했다. 진단 지표는 정식 품질 성능으로 사용하지 않는다.
- 실제 campaign 실행기의 `verify_gate()`도 최종 기록을 승인했다. seed42 CPU 완료·백업 후 seed123 GPU0 → seed2026 GPU1로 자동 진행할 준비가 끝났다. seed42가 끝나기 전에 다른 정식 seed를 시작하지 않는다.
- 검증 증거: `ai/config/stgcn-gpu-compatibility-20261026.json`; 설치 버전: `ai/config/stgcn-gpu-runtime-freeze-20261026.txt`. 원본 gate SHA-256은 `123e22beac5098a48e1988c2affc85451e99cf610c31dfd47904a56381474f83`이다.

GPU 검증을 통과했으며, 정식 세 seed 학습·test·최종 latency/size benchmark는 계속 진행 중이다.
