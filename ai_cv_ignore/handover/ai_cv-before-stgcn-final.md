# CV 인수인계 — 신유원 역할 범위

기준일: **2026-10-25 (Asia/Seoul)**. 현재 개발 기본 모델은 **TCN-CTC seed 42**다. BiLSTM·TCN의 정식 학습과 벤치마크는 완료됐다. ST-GCN의 이전 진단 실패는 보존했고, 같은 train20의 정규화 분리 진단에서 원래 gate(WER≤0.05)를 WER=0으로 통과해 **v2 정식 학습을 재개했다**. 모델 비교와 선택 근거는 [bench_mark.md](bench_mark.md), 노트북 실행법은 [sms-demo/README.md](sms-demo/README.md)를 먼저 읽는다. ST-GCN의 최신 실행 단계·완료 여부는 [v2 실행 보고서](ai/reports/ST-GCN_training_benchmark_v2.md)와 `ai/artifacts/sentence-stgcn-benchmark-v2/protocol/status.json`을 확인한다.

## 자료 범위와 확인 한계

사용자가 지정한 [CV 작업 노션 페이지](https://app.notion.com/p/39b7bd56bab180f1bbd5f48a55e8cee7?source=copy_link)는 연결된 Notion에서 `object_not_found (404)`가 반환됐고 웹에서도 열리지 않았다. 따라서 **노션 내용까지 대조한 인수인계는 아직 완료되지 않았다.** 아래는 저장소 코드, 과거 문서, 실제 학습 산출물로 확인한 CV 역할의 진행 내용이다. 신유원 개인의 작업별 담당 여부·노션의 별도 결정은 확인하지 못했으며 추정해 넣지 않았다. 페이지 접근이 가능해지면 담당 귀속과 최종 결정을 보완한다.

근거: [BiLSTM 구현·설계 기록](ai_cv_ignore/BiLSTM!!!.md), [TCN 설계 기록](ai_cv_ignore/TCN!!!.md), [ST-GCN 설계 기록](ai_cv_ignore/ST-GCN!!!.md), [BiLSTM 완료 보고서](ai_cv_ignore/BiLSTM_training_benchmark.md), [TCN 완료 보고서](ai_cv_ignore/TCN_training_benchmark.md), [ST-GCN 당시 실행 기록](ai_cv_ignore/ST-GCN_training_benchmark.md). 과거 문서의 ‘진행 중’ 표기는 작성 시점 기록이며, 현재 상태는 이번에 실제 파일에서 확인한 [상태·수치 스냅샷](ai/config/benchmark-evidence-20261025.json)을 우선한다.

## 지금까지 진행한 내용

| 단계 | 구현·확인한 내용 | 다음 개발자가 구분할 점 |
|---|---|---|
| 초기 단어 모델 | MediaPipe/AI Hub 특징, 단어 분류, signer 분할, 학습·평가·export·웹캠 코드 작성 | 초기 3D 529차원·15프레임 계획은 현재 문장 모델 계약과 다름 |
| common2d 정리 | AI Hub OpenPose와 MediaPipe를 canonical74 의미 순서로 변환하고 2D 좌표·결측 mask 처리 | 실제 문장 입력은 프레임당 465차원 |
| 단어 의미 정정 | 정정 49-label BiLSTM baseline 학습 완료. val macro-F1 0.977411, test 0.980650 | 단어 분류 지표이며 문장 WER와 비교 불가. 모든 class recall gate를 통과한 배포 인증은 아님 |
| 자연 문장 전환 | 인위적 단어 이어붙이기 대신 REAL/SEN 원문 gloss 순서·반복 보존, CTC 인식 경로 구현 | 출력은 gloss 배열. 자연어 생성/번역 모델은 포함하지 않음 |
| 문장 어휘·데이터 | train signer 기반 318-gloss 조사 후 별도의 새 문장 50-gloss 실험 진행, keypoint 선택·추출·압축·prune와 receipt/hash 확인 | 318개 어휘 실험과 현재 50개 결과를 섞지 않음 |
| BiLSTM 문장 모델 | 2층 bidirectional hidden256 + CTC, scratch 3 seeds, 학습·val·test·TorchScript·자원 측정 완료(10/23) | 입력 불량 1개 포함 `completed_with_input_failure` |
| TCN 문장 모델 | residual dilated non-causal TCN-CTC width256/6 blocks/k3, 동일 데이터·예산으로 3 seeds 완료(10/24) | 구현은 `TCN!!!.md`의 6/k3. 공통 제안의 4/k9와 다름 |
| ST-GCN 문장 모델 | canonical74 graph·temporal 4 blocks·CTC, loader·export·학습/평가 실행기·회귀 검증 구현 | 400epoch 진단 최저 train-subset WER 0.0526316 > gate 0.05. 10/24 09:36 KST 실패. 정식 학습·test·latency 없음 |
| 이번 인수인계 | 세 모델 실행기, 독립 노트북 패키지 생성기, 요약 문서·벤치마크 근거 스냅샷 작성, 백엔드·과거 문서·테스트 보관 | ST-GCN 진단 가중치는 `--allow-diagnostic`을 명시해야 실행 가능 |

49-label 이력 근거는 [단어 의미 정정·학습 기록](<ai_cv_ignore/new label BiLSTM word.md>), 318-label 조사 근거는 [문장 친화 어휘 계획](ai_cv_ignore/BiLSTM_new-word_sentence.md)에 있다. 원천 데이터 정리 이력 때문에 과거 raw JSON 전체가 남아 있다고 가정하지 않는다. 이전 보존 목록·receipt를 먼저 확인한다.

## 현재 입력·출력 계약

```text
AI Hub OpenPose JSON 또는 MediaPipe 영상/카메라
  → canonical74: 왼손21 + 오른손21 + 얼굴20 + 몸12
  → xy [T,74,2] + landmark_mask [T,74]
  → 공통 전처리 features float32 [T,465]
  → TCN / BiLSTM / ST-GCN + CTC
  → greedy CTC decoding
  → {"sample_id": "...", "predicted_glosses": ["여기", "명동", "지하철"]}
```

스키마는 `canonical74-common2d-v1`, feature version은 `common2d74-v1`, task는 `continuous_sign_recognition_ctc`다. ID 0은 blank, gloss ID는 1~50이며 `ai/config/sentence-new-friendly50-v1-labels.txt`의 순서를 유지한다. 전처리는 어깨 중심·크기 정규화, 짧은 결측 보간, 관측 mask를 사용한다. 실제 전체 문장 길이 T를 유지하며 고정 15/45프레임 단어 window로 바꾸지 않는다. 배치 padding의 prefix time mask와 관절 검출 mask는 별개다.

현재 모델은 모두 문장이 끝난 뒤 전체 입력을 인식한다. 스트리밍 확정 출력이나 자동 문장 경계 검출이 아니다. 카메라 데모는 사용자가 Space로 문장 경계를 정한다. 영상의 모델 입력은 좌우 반전하지 않고 미리보기만 반전한다.

## 데이터와 재현에 필요한 파일

- 정면 F source-backed closed: train **8,262**, val **1,181**, test **1,187**문장. Multi-gloss는 **7,637 / 1,091 / 1,099**문장이다.
- Train: REAL01~16 중 REAL06/08 제외(14명). Val: REAL06/08. Test: REAL17/18. 세 seed는 **42/123/2026**, 기본 실행 seed는 사전 지정 **42**다.
- 공통 manifest·NPZ·receipt: `ai/artifacts/sentence-benchmark-v1/data/`. 세 모델이 동일한 입력을 사용한다.
- 모델별 결과 루트: `ai/artifacts/sentence-benchmark-v1/`, `sentence-tcn-benchmark-v1/`, `sentence-stgcn-benchmark-v1/`.
- 학습: `runs/<model>/seed-*/{best.pt,last.pt,history.json,config.json}`. 완료 모델의 export: `exports/<model>/seed-*/model-scripted.pt`와 metadata/vocabulary/decoder 파일.
- Protocol, predictions, latency, reports를 함께 보존한다. 경로를 옮기면 기존 frozen protocol·receipt·절대 경로 검사를 재확인해야 하므로 이번 정리에서 `ai/artifacts`는 이동하지 않았다.
- `.pt`·`.onnx`·원천 데이터·`ai/artifacts`는 Git 제외 대상이다. **GitHub clone은 모델/데이터 백업이 아니다.** 다음 개발자에게 별도로 전달하거나 전체 준비된 `aaa/sms-demo`를 복사한다. `prepare_demo.py`는 기존 로컬 파일을 복사하며 다운로드·재학습하지 않는다.

## 코드 위치와 실행

| 경로 | 역할 |
|---|---|
| `ai/src/cv_pipeline/preprocess.py`, `canonical_schema.py`, `aihub_openpose_adapter.py` | canonical74 매핑·공통 전처리 |
| `build_sentence_manifest.py`, `build_sentence_features.py` | 원문 문장·gloss·분할 보존과 문장 NPZ/receipt 생성 |
| `sequence.py`, `sentence_tcn.py`, `sentence_stgcn.py` | CTC·모델 구조·decode·데이터 계약 |
| `sentence_runtime.py`, `sentence_session.py` | checkpoint 검증과 reference 없는 start/append/finish 추론 |
| `train_sequence.py`, `evaluate_sequence.py`, `export_sequence.py` | 문장 학습·고정 protocol 평가·export |
| `freeze_sequence_protocol.py`, `benchmark_sentence_latency.py`, `benchmark_model_size.py`, `report_*benchmark.py` | 동결·속도/크기·요약 보고 |
| `ai/scripts/run_sentence_*_campaign.py` | 모델별 단계 실행·완료 단계 유지·epoch 재개 |
| `sms-demo/test_bilstm.py`, `test_tcn.py`, `test_stgcn.py` | 노트북 테스트 실행기 |
| `sms-demo/prepare_demo.py` | 모델·runtime·validation 예제를 포함한 독립 폴더 생성 |

서버 저장소에서 CV 개발 환경은 `python -m pip install -e 'ai[dev]'`로 설치한다. 카메라는 별도의 데모 가상환경에서 설치한다([설명](sms-demo/README.md)).

```bash
# 저장소 루트에서 독립 데모 준비 → aaa/sms-demo 생성
python sms-demo/prepare_demo.py
# 복사된 폴더에서 설치 후 실행
python test_tcn.py --sample
python test_tcn.py --camera 0
# 보관한 회귀 테스트 실행 (pytest 설치 필요)
python -m pytest ai_cv_ignore/ai/tests -q
```

서버 개발 환경은 GUI 없는 OpenCV를 사용한다. 노트북 카메라용 GUI 패키지와 혼합하지 않는다. `ai/pyproject.toml`은 현재 CV 패키지만 설치하도록 정리했으며, 보관된 FastAPI 앱은 설치 대상에서 제외했다.

## 보관 정책과 다음 작업

`ai_cv_ignore/`는 **Git에 포함하는 보관 폴더**다. `.gitignore`로 숨긴 휴지통이 아니다. 과거 루트 Markdown, CV 초기 계획, backend 전체, contracts, 컨테이너/Makefile, FastAPI 샘플, notebook, 이전 모델 보존 목록, 기존 테스트를 원래 상대 구조로 옮겼다. 원본 문서 안의 옛 절대 경로는 당시 기록이며 현재 정리 위치는 이 문서의 링크를 사용한다. 보관된 backend/compose는 과거 배치 기준이므로 이 위치에서 바로 서비스 실행을 보장하지 않는다.

핵심 CV 소스·학습 실행기·현행 labels/graph·모델/데이터는 유지한다. 기존 테스트는 보관 위치에서도 현행 소스와 fixture를 찾도록 경로를 조정했다. 데모 원본은 저장소 `sms-demo/`, 실제 노트북 전달본은 형제 폴더 `aaa/sms-demo/`에 둔다. Git이 저장소 밖 형제 폴더를 추적할 수 없으므로 실행 코드와 생성기를 저장소 안에도 보존한다.

다음 개발자는 먼저 TCN seed42로 NPZ 실행을 확인하고 실제 노트북 카메라/영상에서 MediaPipe domain 차이를 검증한다. ST-GCN은 `protocol/status.json`, `runs/diagnostic-overfit20-v2/history.json`, `reports/diagnostic-overfit20-v2.log`를 보고 gate 미달 원인을 분석한다. 진단 WER를 test 성능으로 쓰거나 gate를 사후 완화해 통과로 기록하지 않는다. 새 정식 campaign은 기존 실패 기록을 보존하고 별도 root/version으로 수행한다. 이후 동일 데이터·선택·동결 규칙으로 3 seeds 학습·export·latency·test를 완료해야 세 모델 최종 비교가 가능하다.

### ST-GCN 재개 갱신 — 2026-10-25

위 진단·기존 상태 스냅샷은 v1의 이력이다. 최신 작업은 별도 `ai/artifacts/sentence-stgcn-benchmark-v2/`에서 진행한다. 파일 이동을 반영한 코드 커밋은 `aa9495b`, 재개 전 모델56개 해시 보존 커밋은 `8893eee`다. 보관 위치에서 기존 테스트와 복구 인수 테스트 **114개**를 통과했다.

기존 400epoch 진단의 가중치에 같은 train20·feature·정답·greedy를 적용하고, 진단에서만 dropout과 weight decay를 제거해 추가 1epoch에서 WER=0, exact=1을 확인했다. 원래 WER≤0.05 기준과 표본을 바꾸지 않았다. 이 진단 가중치는 정식 초기값이 아니다. 정식 모델은 dropout0.3·weight_decay1e-4·최대60epoch/patience10의 원래 조건에서 3seed를 각각 scratch로 학습한다.

독립 작업은 `sms-stgcn-campaign-v2-20261025.service`다. 학습·val·실제 export/크기·독립3process latency·protocol 동결·test·export 품질 대조·최종 집계 순서로 실행한다. 새 보고서는 `ai/reports/`에 두고 보관 문서를 덮어쓰지 않는다. v1의 모델·실패 로그·기존 2026-10-25 benchmark-evidence 스냅샷은 과거 근거로 유지한다. 정식 품질·지연·배포 크기는 완료 산출물이 생기기 전까지 미측정이다.

재개 확인 시점의 [실행 근거 스냅샷](ai/config/stgcn-resume-evidence-20261025.json)에는 진단 gate·기존과 동일한 feature hash·정식 seed42의 scratch 설정·학습 진행 로그를 별도로 저장했다. 이는 최종 평가 결과가 아니며 최신 진행은 v2의 원본 상태·history·log를 따른다.

실제 서비스 통합은 `SentenceSession`의 입출력 계약을 기준으로 수행한다. 새로운 signer, 비수어/OOV, 응급·의료 문장, MediaPipe와 OpenPose의 paired 입력, 문장 종료 후 전체 응답 시간을 별도 검증해야 한다. 기존 recognition p95만으로 서비스 1초 목표 달성을 주장하지 않는다.

## 이번 정리의 검증 기록

2026-10-25에 보관 위치에서 기존 CV 회귀 테스트 **111개 통과**를 확인했다. 저장소와 분리한 패키지에서 BiLSTM·TCN·ST-GCN 진단 모델 모두 validation 예제 `NIA_SL_SEN0075_REAL06_F`를 실행해 `['여기', '명동', '지하철']`을 출력했다. 이는 한 예제의 실행 확인이며 새 벤치마크나 일반화 검증이 아니다. 복사본 SHA-256, 진단 모델의 명시적 허용 조건, 다른 모델 checkpoint 거부, 없는 NPZ 오류, 잘못된 thread 설정 거부, JSON 저장과 기존 출력 덮어쓰기 방지, 문서 링크·WER 오류 분해도 확인했다. 실제 노트북 카메라와 MP4/MediaPipe 성능 검증은 이 서버에서 수행하지 못했다.

### ST-GCN 완료 후속 작업 예약 — 2026-10-25

사용자 요청으로 서버의 `sms-stgcn-handover.timer`가 10분마다 v2 진행을 확인하도록 준비했다. 학습·검증뿐 아니라 세 seed의 export/크기·9개 latency process·protocol 동결·test·export 동등성·summary까지 모두 완료되고 학습 서비스가 종료돼야 두 인수인계 문서와 최종 근거를 갱신한다. 감사용 스냅샷·모델별 보고서는 보관 폴더로 옮기고, 노트북 데모의 ST-GCN도 정식 seed42로 갱신한다. 실행/재개에 필요한 CV 코드·설정·모델/데이터는 유지한다.

설정·선택 규칙과 운영 방법은 [점검 설명](ai_cv_ignore/monitoring/README.md)에 있다. 정상 진행은 `ai/artifacts/stgcn-handover-watch/checks.jsonl`에만 기록한다. 완료/실패/조치 필요 때 로컬 데스크톱 알림을 요청하며, 최종 push 성공 후 타이머를 종료한다. 이후 새 커밋 작성자는 `kimwonshin <204710216+kimwonshin@users.noreply.github.com>`을 사용한다. 과거 공개된 Codex 커밋의 이력은 재작성하지 않는다.
