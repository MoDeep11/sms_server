# GPU 최종 비교와 웹 서비스 적용 판단

작성일: 2026-10-28 (KST). 범위: 완료된 GPU 학습 결과, 같은 GPU의 추가 추론 측정, [구현 과제](implement_problem.md)에 따른 적용 가능성 검토.

## 1. 판단 요약

**후속 개발의 기본 후보는 TCN seed42로 유지한다.** BiLSTM은 현재 데이터의 평균 Macro F1이 가장 높지만 TCN과의 차이가 작고, TCN은 더 작은 배포 파일과 빠른 추론이 장점이다. ST-GCN은 가장 작지만 현재 학습 예산에서 인식 품질 손실이 크다. 이는 기존 실험에 대한 공학적 선택이며 웹 서비스의 최종 성능 인증은 아니다. 기존 데모/기본 배포 가중치를 이 보고서 작성만으로 교체하지 않는다.

**현재 벤치마크는 기존 AIHub/OpenPose·약 30fps·50 gloss 문장 조건의 비교 근거로 유효하다. 15fps 웹캠/MediaPipe 서비스의 최종 벤치마크로는 부족하다.** 우선 공통 웹 입력과 독립 개발 평가를 만들고 기존 모델을 그대로 평가한다. 결과에 따라 필요한 모델부터 미세조정하며, 세 모델 전체를 즉시 처음부터 재학습하지 않는다.

이 보고서의 TCN seed42 평가 후보는 `ai/artifacts/sentence-tcn-gpu-benchmark-v1/runs/tcn/seed-42/best.pt`다. 기존 CPU 데모 기본 가중치인 `sentence-tcn-benchmark-v1`과 다르므로, GPU 품질 수치를 기존 노트북 패키지의 품질로 바꿔 말하지 않는다. 새 후보의 checkpoint/export hash는 근거 JSON에 고정했다.

ST-GCN GPU 지연과 최종 측정 검증은 아래의 새 근거 파일에 기록했다. CPU 결과를 GPU 표에 넣거나 과거 test를 새 독립 test로 취급하지 않는다.

## 2. 비교 조건과 지표 정의

- 품질: scratch GPU 학습 seeds **42/123/2026**의 다중 gloss test **1,099문장**. 표의 품질은 3-seed 평균±표본 표준편차(ddof=1)다. 전체 test는 1,187문장이고, 공통 원천 QA 실패 1개는 기존 정책대로 빈 예측으로 포함한다.
- 입력: canonical74/common2d74-v1, `float32 [T,465]`, 50 gloss+blank, 전체 문장, greedy CTC. 평가 수행자는 REAL17/18이다.
- **Macro F1**: 정답·예측 gloss 배열을 Levenshtein 정렬하고 corpus TP/FP/FN으로 계산한, reference support가 있는 gloss의 F1 평균. 단어별 top-1 정확도·문장 완전 일치율과 구분한다.
- **Inference Latency**: RAM에 준비된 특징을 CPU→GPU 전송하고 eager forward와 CTC decode를 마칠 때까지의 시간. CUDA 동기화 전후의 실제 경과시간이다. 최종 대표값은 같은 입력에 대한 model-only 실행이 선행하지 않는 **recognition 단독 프로토콜**이다.
- 속도 대표값: 사전 기본 seed42, validation 실제 길이 분포 **1,181문장**에서 얻은 **독립 3개 process의 p95 중앙값**. 모든 process의 요청을 합쳐 다시 계산한 p95나 3-seed 품질 평균의 속도가 아니다.
- GPU: 물리 **GPU 1 NVIDIA TITAN Xp**, Torch **2.9.1+cu126**, CUDA build12.6, eager FP32, batch1, 동시 요청1, intra-op4/inter-op1. 기존 BiLSTM/TCN 캠페인과 같은 장치·환경·동기화/통계 함수·동일 panel hash를 사용한다. 기존 모듈을 그대로 호출한 결과와 새 단독 프로토콜을 구분한다.
- short/medium/long마다 scope별 warmup20회+측정100회, 이어 실제 validation 1,181개를 각각 한 번씩 측정한다. 길이 균등 panel의 p95와 실제 분포의 p95를 혼합하지 않는다. 측정 process들은 순차 실행한다.
- 실제 validation의 T p50/p95/max는176/247/293프레임이다. 이 속도를15fps 웹 입력의 속도로 환산하지 않는다. 장치/환경/프로토콜을 통일했지만 CPU 전용 코어 격리나 GPU 고정 클럭은 적용하지 않았으며, process별 범위와 장치 상태를 함께 남긴다.
- **Model Size**: seed42의 실제 FP32 TorchScript+필수 vocabulary/runtime/전처리/decoder 소스의 배포 bytes 합. 1 MiB=1,048,576 bytes. optimizer가 든 학습 checkpoint, 중복 audit weights, Python/Torch/CUDA 설치 용량·RAM/VRAM은 제외한다. 파라미터 수만으로 배포 크기를 대체하지 않는다.

먼저 기존 프로토콜 그대로 ST-GCN 3개 seed 각각3회와 TCN/BiLSTM seed42 각각3회, 총15개 process를 측정했다. 추가 검사에서 같은 실제 validation 입력의 model-only→recognition 순서가 실행 준비 상태에 영향을 줄 수 있음을 확인해, **세 모델 seed42 각각 독립3 process, 총9개를 recognition 단독으로 추가 측정**했다. 두 실험을 보존하고 최종 비교에는 후자를 사용한다.

모델 로드·cold start는 따로 기록하고 주 지연값에서는 제외한다. ST-GCN은 기존 CPU 예측과 CUDA eager·CUDA TorchScript의 유효 val/test 전체 gloss 배열도 대조했다. 기존 두 모델의 seed123/2026 속도는 이전 보고서에 보존하며 이 최종 표의 대표 seed를 바꾸지 않는다.

### 측정 순서 문제와 보완

기존 측정 모듈은 실제 validation 표본마다 model-only를 먼저 실행하고 같은 입력의 recognition을 이어 실행한다. TCN의 새 model-only p95는5.509ms인데 recognition은2.270ms였고, 이전 GPU 보고서에도 같은 역전이 있다. 서로 별도 실행한 구간이므로 차이를 전송/decoder 비용으로 빼서 해석할 수 없다. 앞선 forward가 해당 입력 길이의 커널/실행 상태를 준비하는 영향이 가능하며, 정확한 내부 원인을 cuDNN 캐시라고 단정하지 않는다.

따라서 기존 recognition 값은 **같은 입력의 forward 직후라는 조건의 지연**으로 제한해 해석한다. 프로토콜이 세 모델에 같다는 점은 유지되지만, 일반적인 새 입력 recognition의 대표값으로 쓰기에는 부족하다. 추가 프로토콜에서는 같은 panel·입력 순서·warmup20·측정100·실제 validation 분포를 유지하면서 model-only 호출과 사전 GPU 입력 전송을 제거한다. 길이 균등 panel에서의 반복 warmup은 유지하므로 완전한 cold-start 지연과도 구분한다. 실제 서비스의 종료 후 E2E 검증은 여전히 별도다.

## 3. 실측 비교

<!-- GPU_FINAL_TABLE -->
완료 시각: **2026-10-28 10:49:10 KST**. **추가 학습 없이** 기존 프로토콜15개+recognition 단독9개 process의 GPU 지연과 ST-GCN CUDA 품질 일치 확인을 완료했다. 기존 소스·summary·checkpoint·배포 파일의 보존 hash도 확인했다.

| 모델 | Test multi Macro F1 % ↑ | WER % ↓ | 문장 완전 일치 % ↑ | GPU 단독 recognition p50 / p95 ms ↓ | 배포 MiB ↓ | 활성 추론 파라미터 |
|---|---:|---:|---:|---:|---:|---:|
| BiLSTM | 99.3123 ± 0.3087 | 0.7475 ± 0.2625 | 97.6342 ± 0.8340 | 8.459 / 11.605 | 11.842 | 3,084,757 |
| TCN | 99.2677 ± 0.1324 | 1.0952 ± 0.4196 | 96.4816 ± 1.3259 | 2.269 / 5.714 | 9.646 | 2,501,845 |
| ST-GCN | 87.3183 ± 3.6161 | 9.9522 ± 2.2312 | 68.1832 ± 7.5717 | 8.896 / 12.417 | 1.475 | 354,133 |

품질의 ±는 %p 단위 seed 표준편차다. 속도·크기는 기본 seed42다. 속도는 eager, 크기는 실제 export package이며 export의 배열 일치는 속도 일치까지 뜻하지 않는다.

| 모델 seed42 | 기존 model-only p95 ms | 기존 recognition p95 ms | 단독 recognition p95의 process별 값 ms | TorchScript bytes | 필수 배포 bytes |
|---|---:|---:|---|---:|---:|
| BiLSTM | 11.324 | 12.104 | 11.571 / 11.605 / 11.635 | 12,366,734 | 12,416,782 |
| TCN | 5.509 | 2.270 | 5.679 / 5.735 / 5.714 | 10,060,446 | 10,114,951 |
| ST-GCN | 12.151 | 12.369 | 12.619 / 12.417 / 12.409 | 1,487,178 | 1,546,543 |

아래 ST-GCN 3-seed 보조 표는 **기존 model-only→recognition 프로토콜**이다. 최종 대표값인 위 단독 측정 표와 혼합하지 않는다.

| ST-GCN seed | 기존 CUDA recognition p50 / p95 ms | p95 process 범위 ms |
|---|---:|---:|
| 42 | 8.868 / 12.369 | 12.347–12.543 |
| 123 | 8.909 / 12.537 | 12.380–12.618 |
| 2026 | 8.998 / 12.602 | 12.599–12.743 |

단독 측정에서 TCN의 recognition p95는 BiLSTM의 약 **49.2% 수준**이다(지연비 BiLSTM:TCN=2.03:1). 기존 GPU 보고서의 BiLSTM12.160ms/TCN2.276ms는 앞선 forward가 있는 프로토콜의 값으로 구분해 보존한다. ST-GCN의 과거 약62ms는 CPU 값이다.

ST-GCN 3개 seed 모두 val1,181개와 test1,187개(유효1,186+기존 QA 거부1)의 기존 예측 정책을 유지했다. 유효 입력의 CPU eager/CUDA eager/CUDA TorchScript gloss 배열이 모두 동일해, 기존 품질 점수를 GPU 추론에도 사용할 수 있음을 확인했다. 입력 자체가 달라지는 웹 환경의 품질 일치를 보장하는 검사는 아니다.
<!-- /GPU_FINAL_TABLE -->

WER는 `(S+D+I)/정답 토큰 수`이며 낮을수록 좋다. Macro F1은 희소 gloss를 함께 살피고 WER/완전 일치율은 순서·누락·문장 전체의 오류를 보완한다. F1 하나만으로 서비스 신뢰성을 판정하지 않는다.

### 품질과 자원에 따른 선택 근거

1. **BiLSTM 품질 우위는 관측 평균의 우위다.** Test multi Macro F1은 BiLSTM 99.3123%, TCN 99.2677%로 차이는 **0.0446%p**다. 각각의 seed 간 표준편차는 0.3087%p/0.1324%p다. 한편 WER는0.7475% 대1.0952%, 완전 일치율은97.6342% 대96.4816%이므로 F1 차이가 작다는 이유로 BiLSTM의 누락·순서·문장 품질 이점을 무시하지 않는다. 이 표준편차는 사용자 표본에 대한 신뢰구간이 아니며, 차이가 작다는 사실만으로 통계적 동등성·유의한 우위를 확정하지 않는다. Test를 관측한 뒤 하드웨어를 통일한 재실험이므로 이 차이를 기준으로 반복 튜닝하지 않는다.
2. **TCN은 품질 근접 후보 중 자원 효율을 우선하는 개발 기본값이다.** 배포 크기는 BiLSTM 대비 약18.5% 작다. 검증 multi WER 평균도 BiLSTM 0.003330, TCN 0.003856으로 차이가 작다. 과거 CPU 선택 규칙의 `최소 val WER+0.01 절대값` 기준을 GPU 검증 결과에 적용해도 두 모델 모두 후보이며 ST-GCN은 제외된다. 이번 해석은 결과 확인 후의 운영 판단으로, 새로운 사전등록 실험이라고 주장하지 않는다.
3. **ST-GCN은 소형 모델 후보로 보존한다.** 배포 크기는 약1.475MiB이지만 F1은 TCN보다 약11.95%p 낮고 seed 변동도 크다. 작은 파라미터 수가 빠른 실행을 보장하지 않으므로 실제 GPU 지연과 함께 판단한다. 세 후보 중 어느 모델도 F1·속도·크기 모든 항목에서 우월하지 않으며, 임의의 가중 합산 점수로 결론을 강제하지 않는다.
4. ST-GCN seed42는 마지막60epoch에서 best를 갱신했고 val multi WER가 epoch59의0.07729에서 epoch60의0.06835로 개선됐다. 다른 seed도60epoch 예산을 모두 사용했다. 따라서 현재 결과는 **이 구조·전처리·최대60epoch 예산의 결과**이며 ST-GCN 계열의 성능 상한을 입증하지 않는다. 추가 예산/구조 튜닝은 웹 입력 검증 이후 별도 실험으로 다룬다.
5. 서비스는 종료 버튼 이후 전체 문장을 처리한다. 이 조건에서 BiLSTM의 양방향 처리 자체는 결격 사유가 아니다. 모델 지연 수 ms와 배포 크기 약2.2MiB의 차이가 실제 운영의 제약인지 아직 정해지지 않았다. MediaPipe를 포함한 종료→결과 p95가 목표를 만족하고 웹 문장 품질 이점이 재현되면 **서비스 모델은 BiLSTM을 선택하는 것도 합리적**이다. TCN을 개발 기본값으로 유지한다는 결정과 웹 최종 선택을 구분한다.

## 4. `implement_problem.md`에 비춘 유효성

### 실제 데이터 감사 결과

[데이터 감사 JSON](ai/config/benchmark-domain-audit-20261028.json)은 기존 manifest와 특징 메타데이터를 읽어 다음을 확인했다.

| 항목 | 확인 결과 | 해석 |
|---|---|---|
| 학습/검증/test | 8,262 / 1,181 / 1,187문장 | 세 모델 공통 분모 |
| 수행자 분리 | train14명, val REAL06/08, test REAL17/18, 교집합0 | 기존 수행자 분리 평가의 근거 |
| sample/utterance group | split 간 교집합0 | 같은 수행 영상이 분할 사이에 직접 중복되는 문제는 manifest ID 수준에서 없음. 원본 영상 전체의 시각적 중복 감사까지 했다는 뜻은 아님 |
| 정답 문장 구성 | train 고유 gloss 배열250개, test240개 | 문장 수가 독립적인 문장 구성 수와 같지 않음 |
| 문장 번호/배열 중복 | train-test 공통 SEN603개; test1,187개 중1,186개 배열이 train에도 존재 | 익숙한 문장 구성의 새 수행자 평가. 새로운 문장 조합 일반화 증거가 매우 제한적 |
| 특징 원천 | train8,262/val1,181/test유효1,186 모두 `aihub_openpose` | MediaPipe 실입력 성능을 측정한 결과가 아님 |
| 시간 분포 | 유효 특징의 split별 fps 중앙값 약30.0 | 15fps 서비스와 다름. 모든 표본이 정확히30fps라고 가정하지 않음 |
| 지원 어휘 | 50 gloss, test에도 50개 존재 | 어휘 밖 입력 거절·자유 수어 전체 도메인 성능을 포함하지 않음 |
| 희소 gloss | 전체 test에서 `방법`2회, `바꾸다`4회 | 고점 F1이어도 희소 표현의 안정성을 확정하기 어려움 |
| 기존 불량 입력 | `NIA_SL_SEN0734_REAL17_F`, 특징 메타데이터 없음 | 이미 동결된 QA 실패로 빈 예측 처리. 분모에서 삭제하지 않음 |

같은 문장 번호가 수행자별로 반복되는 것은 이 평가 설계에서 곧바로 동일 영상 누출을 뜻하지 않는다. 다만 **수행자 일반화와 새로운 문장 조합 일반화는 다른 문제**다. 새 웹 평가는 두 축을 구분하고, 같은 원본·증강·리샘플링 버전이 split을 넘지 않게 한다.

위 fps는 기존 receipt의 `유효 프레임 수/annotation duration`이다. 실제 브라우저 프레임 도착시간이나 원본 MP4 PTS를 새로 검사한 수치는 아니다.

### 서비스 요구별 판정

| 서비스 조건 | 현재 벤치마크의 설명 범위 | 보완 |
|---|---|---|
| 시작~종료가 한 문장, 출력은 gloss 배열 | 전체 문장 CTC 평가와 부합 | 15프레임 단위 고립 단어 top-1 누적으로 바꿀 이유 없음 |
| 웹15fps·MediaPipe | 불충분 | 동일 영상의 추출기/시간 정책 비교와 실제 웹 입력 평가 |
| 버튼 조작·손 올림/내림 포함 | 직접 평가하지 않음 | 무절단 입력부터 첫/마지막 gloss 누락·앞뒤 삽입을 측정 |
| 반복 gloss·긴 hold·가림·드롭 | 현재 요약 점수로 충분히 분리되지 않음 | 별도 그룹/오류 유형 보고, blank/repeat·CTC 정렬 가능 길이 확인 |
| 토큰별 confidence | F1과 softmax만으로 정답 확률을 보장하지 않음 | 출력 발생별 점수와 독립 보정/coverage 평가 |
| 표정 기반 의문 후보 | 이 벤치마크 대상 아님 | 공통 얼굴 규칙 엔진과 별도 질문/비질문 정답 평가 |
| 종료 후 서비스 응답 | recognition 지연만 있음 | 전송·decode·MediaPipe·QA·특징·대기·추론·후처리를 포함한 p50/p95 |
| 배포 환경 | 지정 TITAN Xp·eager FP32 기준 | 실제 서버/노트북·실제 export runtime·동시 요청에서 재측정 |

**판정: 내부 기준선 비교는 유지하되 웹 최종 선택은 보류한다.** F1이 높다는 이유로 도메인 차이를 무시할 수도 없고, 도메인이 다르다는 이유로 기존 학습 전체를 무효라고 선언할 수도 없다. 현재 자료만으로 웹 성능 하락의 크기나 전체 재학습의 필요성을 확정할 수 없다.

## 5. 전체 재학습 여부와 권고 실행 순서

### 먼저 해야 하는 공통 검증

1. **입력 계약 동결:** 15fps는 초당 프레임 수로 정의하고 원본 타임스탬프·좌우·미러링·누락을 보존한다. 기존 `[T,465]`/74점 순서를 유지하고 얼굴 보조 정보는 별도 저장한다. FPS·좌표·특징 정의가 바뀌면 새 버전을 부여한다.
2. **재학습 없는 기준선:** 동일 원본에 대해 기존 OpenPose/약30fps, OpenPose/15fps, MediaPipe/15fps의 입력 차이를 개발용으로 비교한다. 15fps 특징은 원시 좌표·관측 mask에서 다시 계산한다. `features[::2]`만 사용하면 기존 인접 프레임 차분 velocity가 새 시간 간격과 맞지 않는다. 저fps의 부족한 CTC 정렬 길이도 점검한다. 이 통제 실험은 실제 웹 입력 평가를 대체하지 않는다.
3. **독립 웹 개발/보정/test:** 지원50gloss에서 익숙한 구성/새 구성, 새 수행자, 길이·속도·반복·앞뒤 조작·가림/OOV/no_sign을 포함한다. 사용자·세션·원본 영상을 그룹으로 묶고 새 구성 평가에서는 정답 배열/문장 템플릿 중복도 분리한다. 보정/모델 선택에는 개발 데이터만 사용하고 마지막 독립 test를 한 번 확인한다. 기존 test를 다시 나눈 것만으로 미관측 test라고 주장하지 않는다.
4. **공통 기능 평가:** 무절단 전체 입력, 공통 QA·CTC 토큰 점수·공통 표정 엔진·거절 정책을 세 모델에 동일 적용한다. 값이 보정되기 전에는 `raw_score`, `confidence=null`, `calibration_status=uncalibrated`로 의미를 구분한다.
5. **선택 목표 동결:** 허용 WER/F1 저하, 첫/마지막 gloss 오류, 거절 후 오류율/coverage, 종료→결과 p95·배포 크기 한도를 개발 결과와 서비스 요구로 정한다. 이 보고서에서 근거 없는 임계값이나 “종료 후1초 보장”을 만들어 확정하지 않는다.

현재 추출한 REAL01 영상276개는 기존 **학습 수행자/학습 대상**이며, 추출기 비교와 적응 학습의 출발점으로 활용할 수 있다. 이를 새 수행자 독립 test라고 쓰거나 아직 확보하지 않은 나머지306개가 준비된 것으로 가정하지 않는다. 웹 일반화 결론에는 별도 수행자·세션 영상이 필요하다.

### 관측 결과에 따른 학습 결정

| 개발 평가 결과 | 조치 | 전체 scratch 재학습 판단 |
|---|---|---|
| 기존 가중치가 웹 목표 충족 | 입력 어댑터·QA·점수 보정·표정 모듈 구현 후 독립 test | 불필요 |
| 같은465차원이나 MediaPipe/15fps에서 성능 저하 | TCN과 BiLSTM을 웹/MediaPipe 학습 데이터로 먼저 미세조정. 시간·관측·앞뒤 여유 동작 증강은 개발 검증 후 적용. 기존 도메인 회귀도 보고 | 우선 미세조정, 자동으로 세 모델 scratch를 선택하지 않음 |
| 점 순서·차원·좌표/velocity 정의 변경, 라벨/원천 매칭 오류 또는 실제 split 누출 발견 | 공통 데이터 계약 수정·새 feature version·깨끗한 그룹 분리 후 모든 영향을 받은 모델을 재학습/재평가 | 기존 비교의 공통 조건을 복구하려면 필요. scratch와 부분 전이 중 유효한 방식을 별도 검증 |
| 미세조정으로 목표 미달 또는 독립 기준선에서 scratch가 낫다고 확인 | 동일 웹 데이터·예산의 scratch 기준선과 비교, 필요한 후보만 확대 | 근거가 생긴 모델부터 수행 |
| ST-GCN만 낮은 품질/높은 seed 변동 | 노드/좌우/mask·graph/global 경로·시간 수용영역을 우선 감사. 이후 별도 학습 예산/학습률/구조 개발 실험 | 현재 기본 후보 선정 때문에 세 모델 전체를 다시 학습할 필요 없음 |

confidence 사후 보정이나 얼굴 규칙 엔진 추가는 그 자체로 gloss 모델 전체 재학습을 요구하지 않는다. 반대로 인식 입력을 바꾸고 과거 가중치의 동작이 같다고 가정해서는 안 된다. 모든 새 실험은 과거 CPU/GPU 가중치·특징·예측을 보존한 별도 경로에서 수행한다.

## 6. 다른 모델을 함께 쓰는 방안

**우선은 TCN 단일 인식+공통 QA/표정 모듈이다.** 표정은 BiLSTM/TCN/ST-GCN 중 인식기를 바꿔 붙이는 기능과 분리한다. 현재 자산은 gloss 인식 모델이고 의문문 판별 성능을 검증한 모델이 아니다.

| 방안 | 기대와 비용 | 현재 권고 |
|---|---|---|
| TCN 단독 | 가장 단순한 인식 경로, 빠른 기준선 | 우선 구현·웹 평가 |
| BiLSTM 단독 | 기존 평균 F1/WER 우위, 종료 후 전체 입력 사용 가능 | 웹 품질 이득이 확인되거나 지연 목표를 충분히 만족하면 대안 |
| TCN→필요 시 BiLSTM 재검토 | 오류가 상호 보완적이면 저신뢰 입력을 추가 검토할 가능성. 두 모델 적재 크기와 조건부 추가 지연 발생 | 실험 후보. 보정 데이터에서 routing·coverage·정확도·전체 p95를 검증한 뒤 채택 |
| 세 모델 상시 앙상블/다수결 | 자원·운영·정렬 비용 증가. 낮은 ST-GCN 단독 F1도 개선을 보장하지 않음 | 현재 근거로 도입하지 않음 |
| 고립 단어 분류기 누적 | 통제된 단어 연습 모드에는 가능. 문장 내부 경계 문제는 별도로 남음 | 현재 문장 서비스의 대체 경로로 채택하지 않음 |
| 새 대형 인식 모델 도입 | 입력 도메인/정답 문제를 해결한다는 보장 없음, 데이터·학습·배포 비용 증가 | 기존 후보의 웹 실패 원인을 확인한 후 검토 |

BiLSTM 재검토를 시험한다면 동일 입력에서 **각 모델만 맞힌 오류의 비율**을 먼저 개발 데이터로 조사한다. 두 모델 모두 잘못된 입력을 함께 확신할 수 있으므로, 일치가 정답이라는 보장은 없다. 원점수 크기를 그대로 비교하거나 불일치 시 무조건 BiLSTM/LLM으로 정답을 결정하지 않는다. 불일치/입력 불량은 확인·재입력으로 처리하는 보수적 정책도 함께 평가한다. LLM이 gloss 누락을 추측해 채우도록 하지 않는다.

CTC는 정렬 시점이 모델마다 다를 수 있어 출력 문자열 다수결이나 frame logits 평균을 바로 붙이지 않는다. 앙상블 decoder를 도입하면 별도 버전으로 동결·평가한다. 조건부 재추론 p95는 두 모델 p95의 단순 합으로 계산하지 않고 실제 routing 요청에서 측정한다.

## 7. 근거·재현·제한

- [GPU 품질·자원·새 속도 근거](ai/config/benchmark-evidence-gpu-final-20261028.json): source summary hash, checkpoint/export hash, raw latency hash, process별 분포, 실행 환경, ST-GCN CPU/CUDA/export 일치 결과. 실측 완료 및 기존 결과 보존을 확인했다.
- [데이터 감사](ai/config/benchmark-domain-audit-20261028.json), [감사 실행기](ai_cv_ignore/benchmark_tools/audit_benchmark_domain.py), [GPU 추가 측정 실행기](ai_cv_ignore/benchmark_tools/run_gpu_latency_final.py).
- [Recognition 단독 측정 실행기](ai_cv_ignore/benchmark_tools/measure_gpu_recognition_isolated.py): 앞선 model-only 실행 없이 세 모델을 공통 조건으로 측정한다. 기존 프로토콜 산출물을 덮어쓰지 않는다.
- 기존 보고서: [BiLSTM GPU](ai/reports/BiLSTM_GPU_20261027.md), [TCN GPU](ai/reports/TCN_GPU_20261027.md), [ST-GCN GPU 학습·CPU 지연](ai/reports/ST-GCN_GPU_seed42_20261027.md). 과거 [CPU 최종 비교](bench_mark.md)와 새 GPU 표를 구분한다.
- 새 원시 산출물: `ai/artifacts/sentence-gpu-latency-final-20261028/`. 가중치·NPZ·request별 raw JSONL은 Git 제외이며 이 머신의 파일이 필요하다. 재실행은 기존 결과를 덮어쓰지 않는 새 버전 경로에서 수행한다.
- 검증: 기존15개 process의 raw44,430건과 단독9개 process의 raw13,329건, 총57,759건의 hash·공통 조건·요청 수를 점검하고 raw에서 p50/p95를 다시 계산해 일치를 확인했다(각 실험 디렉터리의 `measurement-validation.json`). 기존 benchmark resource/metric 회귀 검사도8개 통과했다.

재현 명령은 저장소 루트에서 다음과 같다. GPU 실행에는 물리 GPU1이 사용 가능하고 다른 compute 작업이 없어야 한다.

```bash
ai/.venv-gpu/bin/python ai_cv_ignore/benchmark_tools/audit_benchmark_domain.py
ai/.venv-gpu/bin/python ai_cv_ignore/benchmark_tools/run_gpu_latency_final.py
ai/.venv-gpu/bin/python ai_cv_ignore/benchmark_tools/measure_gpu_recognition_isolated.py
```

구현 판단의 외부 근거는 [CTC 원논문](https://www.cs.toronto.edu/~graves/icml_2006.pdf)의 비분할 시계열 라벨링, [MediaPipe 공식 API](https://ai.google.dev/edge/api/mediapipe/python/mp/tasks/vision/HolisticLandmarker)의 video timestamp 계약, [Guo et al. 2017](https://proceedings.mlr.press/v70/guo17a.html)의 신뢰도 보정 문제를 참고했다. 이는 각각의 개념 근거이며 우리 수어 데이터의 웹 성능·CTC 문장 confidence·앙상블 이득을 실증하는 자료는 아니다. 웹 적용과 학습 우선순위에 관한 권고는 로컬 코드/데이터 감사와 서비스 요구를 바탕으로 한 추론이다.
