# CV 개발 인수인계 — 15fps 최종 통합

## 2026-11-18 native 15fps 연동 자산

현재 기본 모델은 **TCN seed 123**이며 직접 15fps 입력을 사용한다. 문장 모델의 지원 어휘는 50글로스다. 3개 seed의 세 구조 기준선과 두 추출기 공동 학습 TCN을 동일 REAL17에서 비교하고, REAL08 다중 글로스 WER·전체 WER의 3seed 평균으로 구성을 선정한 뒤 해당 구성 안의 최저 WER seed를 선택했다. REAL17은 기존 seed42 공개 평가와 같은 Test를 재사용한다.

선정 체크포인트의 MediaPipe REAL17 3,015편 문장 완전 일치율은 **97.94%**, WER은 **0.62%**다. 최대 6epoch·단일 독립 촬영자 범위의 결과다. [패키지 실행 안내](ai/sign_recognition/README.md) · [3seed CSV](ai/sign_recognition/results/benchmark.csv) · [선정 및 해시](ai/sign_recognition/results/selection.json)

가중치는 [별도 Release](https://github.com/MoDeep11/sms_server/releases/tag/native15-handoff-20261118-cd4e27b2c00b)의 best.pt를 ai/sign_recognition/checkpoints/best.pt에 둔다. 매칭된 inference_profile.json과 vocabulary.json은 저장소와 Release에 함께 제공한다. 모델·전처리는 기존 cv_pipeline을 재사용하며 ai/sign_recognition 아래에 학습·평가·Landmark 추론 진입점을 제공한다.

```bash
python -m pip install -r ai/requirements-cv-dev.txt
python -m cv_pipeline.cv_service --bind 127.0.0.1:50051 --device cpu
```

공통 CV proto에 CALIBRATED_NATIVE15=7을 추가했다. backend는 최신 contracts/proto/cv/v1/cv_service.proto로 클라이언트를 다시 생성하고 이 보정 상태를 정상 결과로 처리한다. 기존 enum 숫자와 요청·응답 필드는 보존했다. Native 입력의 model_frames와 input_frames는 같고 model_timebase_fps=15다. glosses는 순서 있는 문자열 배열이며 confidence와 is_question은 optional 계약을 따른다.

실제 Landmark 및 MP4→JPEG→gRPC→MediaPipe→FLUSH 경로, 질문 비활성·preview를 검사했다. [검증 기록](ai/sign_recognition/results/verification.json)에 실행 범위를 기록한다. backend·LLM·TTS의 실제 배포 환경 전체 경로와 자연 카메라 일반화는 팀 연동 단계에서 확인한다.

## 이전 배포 기록

갱신: **2026-10-28 19:42 KST**. 기본 모델 **TCN seed42**. **15fps 관측→보간된30fps 모델 시간축→문장 CTC+confidence/질문 판별** 경로를 사용한다. 선택 근거·성능·한계는 [최종 벤치마크](bench_mark_final.md), 원본 수치는 [evidence](ai/config/cv15-final-evidence.json)를 따른다.

## 완료한 작업

- 기존 OpenPose 정규화 좌표 캐시를 시간 기준15fps로 선택하고 delta를 다시 계산했다. 원천/기존 결과를 덮어쓰지 않았다. 직접15fps와 시간축복원 경로를 세 모델3seed로 비교했다.
- 기존 GPU 학습 가중치는 유지했다. 개발 데이터의 원래 선택은 BiLSTM이었고 Test 평가 후 사용자 요청으로 배포 기본값을 TCN seed42로 변경했다. [배포 설정](ai/config/cv-deployment.json)과 실험 동결 기록을 구분한다.
- 사용자 확인 정책으로 문장 질문 라벨10,630개를 준비했다. 표시 없음/빈 속성은 비질문, 의문형 tag는 문장 전체 질문이다. [라벨 계약](ai/config/question-label-contract-20261028.json)을 확인한다.
- 질문 모델은 Train14명으로 학습했다. REAL06은 점수 보정, REAL08은 모델/threshold 선택, REAL17/18은 평가다. 선택 질문 모델은 `logistic-C0.01`다.
- 모델별 토큰·문장 confidence 보정과 검토 threshold를 추가했다. 토큰 점수는 CTC 발생별이며 blank/반복을 구분한다.
- `glosses`, `predicted_glosses`, `token_confidences`, `confidence`, `is_question`, 질문 점수/상태, 입력 출처/시간 정책을 반환한다. 질문 관측 실패와 gloss 오류를 구분한다.
- MediaPipe 영상/웹캠 입력은15fps·시간 보존·pose visibility·canonical v2 매핑에 맞췄다. 사용자 요청으로 기존 OpenPose 보정기의 confidence를 반환하고 전이/미검증 상태를 함께 표시한다.
- 세 모델 seed42의 실제 TorchScript를 CUDA에서 유효 val1,181/test1,186개와 대조해 gloss 배열 일치를 확인했다. 휴대용 auxiliary JSON은 학습용 라이브러리 없이 계산한다.
- 회귀176개, raw latency39,987건 재계산, 전체15fps 특징과 profile hash, 실제 일반/질문 예제6개 및 MediaPipe MP4 한 개의 처리 경로를 확인했다. [최종 검증](ai/config/cv15-final-verification.json)을 참고한다. 물리 웹캠/GUI와 실제 사용자 노트북은 직접 시험하지 않았다.

## 실행

현재 공유 실행 경로는 CV 내부 서비스다. 설치·backend 연결 계약은 [서비스 안내](contracts/README.md)를 따른다. 모델 가중치는 별도 전달 자산이다.

```bash
python -m pip install -r ai/requirements-cv.txt
python -m cv_pipeline.cv_service --bind 127.0.0.1:50051 --device cpu
```

기존 개발 가상환경에서는 `PYTHONPATH=ai/src:ai .venv/bin/python -m cv_pipeline.cv_service`로 실행할 수 있다. 영상 리플레이는 `ai/scripts/replay_cv_stream.py`, 자동 실행 검사는 `ai/scripts/smoke_cv_service.py`를 사용한다.

로컬 보관 자료가 있는 서버에서만 노트북 전달 패키지를 생성할 수 있다.

```bash
python cv_ai_ignore/sms-demo/prepare_demo.py --output /새/경로/sms-demo
```

생성한 패키지에서는 `python test_tcn.py --sample`, `--sample-question`으로 시험한다. BiLSTM/ST-GCN은 각 실행 파일을 사용한다. 카메라/영상 옵션과 Space 시작·종료는 로컬 `cv_ai_ignore/sms-demo/README.md`를 따른다. 이 데모 소스·검사·계획 문서는 Git 제외이므로 GitHub clone만으로 제공되지 않는다.

## 구현 위치

| 파일 | 역할 |
|---|---|
| `ai/src/cv_pipeline/cv_result.py` |15fps 선택, 모델 시간축 복원, CTC 발생 점수, 얼굴 요약, portable 보정/질문 판별 |
| `ai/src/cv_pipeline/sentence_session.py` | 시작/append/finish, profile/hash 검증, 입력 QA, CV Result 통합 |
| `ai/src/cv_pipeline/extract_mediapipe.py` |15fps 영상 처리, PTS/FPS fallback, canonical v2/visibility |
| `ai/src/cv_pipeline/preprocess.py` | canonical74/465차원 특징, 버전이 지정된 MediaPipe 매핑 |
| `ai/scripts/run_cv15_campaign.py` | native 데이터 준비·분류/보정·평가 단계 |
| `ai/scripts/run_cv15_final.py` | 개발 확장·동결·native/복원 Test·독립 latency·summary |
| `ai/scripts/report_cv15_final.py` | 완료된 evidence로 이 문서와 벤치마크 생성 |
| `cv_ai_ignore/sms-demo/` (로컬/Git 제외) | 모델별 진입점과 휴대용 패키지 생성 |

## 데이터와 자산

입력은 canonical74 xy/mask에서 만든 float32 `[T,465]`다. `common2d74-v1`의 spatial 정의를 유지하고15fps 선택/차분 재계산은 `normalized-spatial-cache-time15-recompute-delta-v1`로 구분한다. 프레임을 그냥 절반만 자르거나 점 순서·차원을 바꾸지 않는다. Prefix time mask와 관절 관측 mask는 별개다.

원본 corpus: `ai/artifacts/sentence-benchmark-v1/data/`.15fps 캐시/라벨/실험 이력은 `cv15-final-v1`, 최종 결과와 native 비교는 `cv15-final-v2`에 있다. 최종 데이터 경로는 원본15fps 캐시를 참조하므로 전달/백업할 때 두 실험의 의존성을 함께 보존한다. 원본 키포인트는 `/home/modeep/aaa/sms-data/raw/sentence/keypoints-archives/`에 보관되어 있다.

가중치: BiLSTM=`sentence-bilstm-gpu-benchmark-v1`, TCN=`sentence-tcn-gpu-benchmark-v1`, ST-GCN42=`sentence-stgcn-gpu-seed42-v1`의 `runs/<model>/seed-42/best.pt`. 최종 profile은 `ai/artifacts/cv15-final-v2/profiles/`와 `ai/config/inference_profiles/`에 있다. 파일과 hash가 맞는 조합만 사용한다.

가중치·NPZ·raw 예측은 Git 제외이며 별도 전달이 필요하다. 노트북 패키지에는3개 가중치·profile·runtime·개발 예제와 hash 목록을 포함한다. 예제 정답은 추론 입력에 전달하지 않는다.

## 후속 개발자가 지켜야 할 범위

- 질문 인식 성능은 제한적이다. 현재 데이터를 이용한 기능 구현·평가를 완료했지만, 자연 문장 질문을 안정적으로 판별하는 완성된 문법 모델로 주장하지 않는다.
- Test 수행자는2명이고 정답 문장 대부분이 Train과 겹친다. 새로운 사람·새 문장 구성·자연스러운 다중 gloss 질문 검증이 필요하다.
- OpenPose confidence의 MediaPipe 환경 정량 검증은 사용자(CV 담당)의 단순 후속 고려사항이다. 현재는 기존 보정기로 confidence를 계산해 반환하며 `transferred_openpose15_unvalidated` 상태를 표시한다. 미검증을 API 연동·응답의 필수 선행조건으로 두지 않는다. 로컬 보관 `cv_ai_ignore/implementation_problem.md`를 참고한다.
- 입력 거부/표정 관측 실패/저신뢰 상태를 정상 빈 문장이나 평서문으로 바꾸지 않는다. CTC emission span은 물리적인 단어 경계가 아니다.
- 문장 종료 후 전체 입력으로 확정한다. 고립 단어1초 윈도우 누적이나 LLM의 누락 gloss 추측을 기본 경로로 넣지 않는다.
- 종료→음성 재생3초는 전체 경로를 아직 측정하지 않았다. 위 모델 latency만으로 서비스 보장을 하지 않는다.
- 데이터/모델/decoder/시간 정책/보정 파일을 바꾸면 새 버전으로 평가한다. Test를 보정·threshold 학습에 사용하지 않는다.

이전 설계/CPU·GPU 보고서/개발 검사·backend·실험 이력은 로컬 `cv_ai_ignore/`로 통합했다. 이 폴더는 Git에서 제외되므로 새 clone에 포함되지 않는다. 현재 runtime에서 사용하지 않는 문서를 root에 새로 복제하지 않는다. Notion의 과거 역할별 귀속은 접근 불가로 확인하지 못했으며 인수인계 내용은 실제 코드·산출물 기준이다.

## CV 내부 API 서비스

JPEG 스트림용 Protobuf/gRPC 서비스는 [연결·실행 안내](contracts/README.md), [검증 기록](ai/config/cv-service-verification.json)을 따른다. 세부 계획은 로컬 `cv_ai_ignore/api_spec_implementation.md`로 이동했다. `stream_extractor.py`, `stream_session.py`, `inference_worker.py`, `result_adapter.py`, `cv_service.py`와 `contracts/proto/cv/v1/cv_service.proto`가 실행 자산이다. TCN seed42를 공유하며 문장별 추적 상태·중복/순서/FLUSH/취소·선택적 prefix preview를 관리한다.

새 촬영 경로는 시각 반올림을 허용하는 `mediapipe-capture15-nearest-grid-v1-restore30` 정책을 사용한다. 기존 benchmark 캐시·가중치·보정 파일과 당시 runtime 스냅샷을 보존했다. 현재 MediaPipe에서도 `glosses`, 기존 보정기로 추정한 `confidence`, 유효한 `is_question`을 반환한다. 미검증 여부만으로 FALLBACK을 강제하지 않으며 QA·빈 gloss·기존 저신뢰 기준은 유지한다. backend 코드·공통 STOMP 봉투·DB ACK·LLM/TTS는 수정하지 않았다. 개인 표정 calibration과 MediaPipe 전용 확률 보정은 별도 구현하지 않았다.

## 이번까지 진행한 작업과 담당

학습·GPU/15fps 비교, TCN 기본값 선택, 문장/토큰 confidence 보정, 질문 분류기 학습·개발/Test 평가, MediaPipe 매핑/전처리와 JPEG 스트리밍 서비스, 순서/중복/취소/종료 관리, Protobuf 계약/실행 예제를 구현했다. 입력·출력·회귀 검증 기록은 위 문서에 보존한다. **MediaPipe confidence 정량 검증은 사용자(CV 담당자)가 필요에 따라 수행할 단순 고려사항이며, 현재 confidence 반환이나 API 연동을 차단하는 요구사항이 아니다.**

정상 최종 응답은 `TRANSFERRED_OPENPOSE15_UNVALIDATED` 상태와 수치 confidence를 함께 반환한다. prefix preview도 추정값을 반환하지만 `PARTIAL_NOT_CALIBRATED`/`is_final=false`로 구분한다. 입력 거절·질문 비활성/관측 불가에서는 필요한 optional 값을 미설정한다. 이 정책 변경은 MediaPipe 검증 완료를 뜻하지 않는다.

## 저장소 정리와 로컬 보관

공유 인수인계 문서명은 `cv_ai.md`다. `ai_cv_ignore/`의 자료는 `cv_ai_ignore/`로 통합했고, 같은 경로에 파일이 있으면 수정 시각이 최신인 내용을 우선 유지하는 원칙을 적용했다. 실제 통합 시 중복 상대 경로는 없었다. `sms-demo/`, `api_spec_implementation.md`, `implementation_problem.md`도 이 보관 폴더로 이동했다.

`cv_ai_ignore/`는 로컬에 보존하되 `.gitignore` 등록과 기존 추적 해제로 GitHub에서 제외했다. 실행 코드·공통 CV proto·배포 설정·평가 evidence·이 문서와 `bench_mark_final.md`는 계속 추적한다. 세부 보관 자료가 없어도 공유 서비스 설치/연결과 현재 한계를 파악할 수 있도록 핵심 내용은 이 문서와 서비스 안내에 유지한다. 가중치·특징·원시 실험 산출물도 별도 전달 대상이다.
