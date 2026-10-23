# SMS 문장 수어 모델 공통 벤치마킹·테스트 개발 지침

- 작성일: **2026-10-21 (Asia/Seoul)**
- 적용 대상: **BiLSTM-CTC / TCN-CTC / ST-GCN-CTC**, 필요 시 단방향 LSTM-CTC 별도 추가
- 제안 benchmark contract: `sms-sentence-benchmark-v1`
- 목적: 다음 AI 에이전트가 모델 개발과 동시에 **Macro F1, Inference Latency, Model Size** 평가기와 인수 테스트를 구현할 수 있게 측정·집계·검증 규칙을 고정한다.
- 상태: **벤치마크 설계 문서**다. 이 문서 작성 과정에서 모델 코드·학습·데이터·기존 결과를 변경하거나 벤치마크를 실행하지 않았다. 아래 신규 파일·필드는 구현할 계약이며 현재 지원 기능을 뜻하지 않는다.

## 1. 먼저 읽을 자료와 문서 사이 차이

| 자료 | 반영할 내용 |
|---|---|
| [사용자가 붙여넣은 모델 선정 전략](</home/modeep/.codex/attachments/1a8897e4-6abf-4698-a5b3-15b877b7b2cd/붙여넣은 텍스트.txt>) | 동일 조건에서 recurrent / temporal convolution / skeleton graph를 비교하고, 성능·속도·크기를 함께 보고 선택한다 |
| [BiLSTM!!!.md](/home/modeep/aaa/sms_server/BiLSTM!!!.md) | 문장 BiLSTM-CTC 구현 인계, 전체 T 유지, signer split·hash·CTC 반복·test 동결 |
| [TCN!!!.md](/home/modeep/aaa/sms_server/TCN!!!.md) | 50개 어휘의 문장 TCN 설계, padding-safe encoder, 정렬 기반 token F1·지연 측정 |
| [ST-GCN!!!.md](/home/modeep/aaa/sms_server/ST-GCN!!!.md) | 같은 50개 어휘, graph·mask 계약, multi-gloss 평가, 활성 parameter·export 크기 |

요청에 적힌 `TCN!!.md`는 실제 존재하는 **`TCN!!!.md`**를 기준으로 읽었다. 원본 문서는 수정하지 않는다. 첨부 파일을 다른 환경에서 읽을 수 없더라도 본문의 규칙만으로 구현할 수 있어야 한다.

### 1.1 모델과 어휘를 섞지 않는다

붙여넣은 전략의 최초 세 후보는 **LSTM / TCN / ST-GCN**이다. 현재 recurrent 문장 구현은 **양방향 BiLSTM**이므로, 이번 인계의 기본 비교 표에는 `BiLSTM-CTC`라고 쓴다. 단방향 LSTM이 필요하면 실제 단방향 encoder를 추가하고 별도 후보로 기록한다. 이름만 LSTM으로 바꾸지 않는다.

BiLSTM 인계서의 기본 어휘는 **318개**, TCN·ST-GCN 설계서는 아래의 **다른 50개 어휘**다. 기존 318개 checkpoint와 새 50개 모델을 한 순위 표에 넣을 수 없다. 본 문서의 기본 공통 실험은 **세 모델 모두 같은 50개로 scratch 재학습**하는 것이다. 318개 실험은 별도 데이터 버전·표로 남긴다.

```text
공통 어휘 원본: /home/modeep/aaa/sms-data/manifests/new friendly labels.txt
원본 bytes SHA-256:
2367635be06d1848d69f6ae4390a17992638a86bfeff38c4544728e5c98dde98
blank=0, gloss IDs=파일 순서대로 1..50, CTC head=51
```

TCN/ST-GCN 문서의 snapshot 파일명·vocabulary version 명칭이 다르다. 구현 시 **하나의 snapshot과 하나의 ID map**을 선택하고 세 모델 모두 참조하게 한다. 제안 공통 경로는 `/home/modeep/aaa/sms_server/ai/config/sentence-new-friendly50-v1-labels.txt`다. 파일명보다 bytes hash·정규화된 ID map hash 일치가 판정 기준이다. 이 문서가 snapshot을 생성한 것은 아니다.

### 1.2 학습 설정의 충돌은 실험 시작 전에 해소한다

- TCN 문서의 구조 설명은 `4 blocks / kernel 9 / dilations 1,2,4,8`이고, 학습 설정 표에는 `6 blocks / kernel 3 / dilations 1..32`도 있다. ST-GCN 비교안은 전자를 사용한다. 공통 기본안은 **4/k9/1,2,4,8**로 제안하되, 최종 선택은 구조 config와 hash로 고정한다. 후자는 다른 configuration/ablation으로 보고한다.
- TCN·기존 BiLSTM의 전체 closed val WER 선택과 ST-GCN의 multi-gloss val WER 선택이 다르다. 본 공통안은 **multi-gloss corpus val WER 최소 → 전체 closed val WER 최소 → 더 이른 epoch**로 통일한다. 기존 trainer·집계기의 선택 로직도 함께 수정해야 한다.
- batch 8/16 차이는 공통 effective batch를 사전 확정하여 해소한다. 기본안은 16이며 메모리 부족 시 세 모델에 같은 유효 batch와 loss 정규화 정책을 적용한다.

위 결정은 비교를 재현하기 위한 공통안이다. 다른 선택을 하면 새 protocol version에 기록하고 전체 후보에 적용한다. 모델마다 원래 문서의 유리한 조건만 골라 사용하지 않는다.

## 2. 비교 실험의 공통 계약

### 2.1 입력·출력과 실행 방식

```text
같은 자연 문장 canonical74 xy + landmark_mask
  → 같은 common2d float32 [T,465], 전체 문장 길이 유지
  → features [B,Tmax,465] + lengths/time mask
  → 모델별 문장 encoder + CTC head
  → logits [B,Tout,51] + output_lengths [B]
  → 공통 CTC decoder
  → predicted_glosses: list[str]
```

- 문장을 T45로 줄이거나 고립 단어 crop을 이어 붙여 문장 성능을 보고하지 않는다.
- 입력 time mask는 유효 시간의 prefix다. 검출 실패 프레임도 시간에는 남기고 landmark mask로 구분한다.
- decoder는 **output_lengths**까지만 읽는다. stride가 있으면 input length를 그대로 쓰지 않는다. 현재 BiLSTM의 logits-only 반환은 adapter에서 output length를 명시해 공통화한다.
- 기본 비교는 **문장 종료 후 인식**이다. BiLSTM과 non-causal TCN/ST-GCN의 미래 문맥 사용을 기록한다. streaming 평가와 같은 표로 합치지 않는다.
- 추론 함수에 reference gloss·정답 길이·주석 경계를 전달하지 않는다. 채점기는 추론 이후 reference와 결합한다.

### 2.2 데이터와 학습 조건

| 항목 | 공통 규칙 |
|---|---|
| train | REAL01~16 중 REAL06/08 제외, 14명 |
| val | REAL06, REAL08 |
| test | 원천 AI Hub Validation의 REAL17, REAL18 |
| 기본 angle | 정면 F. D/F/L/R/U는 별도 프로필 |
| 학습 대상 | 같은 source-backed closed-vocabulary 자연 문장. single+multi 모두 유지 |
| 평가 집합 | 같은 sample IDs·reference 배열·feature bytes. 전체 closed / multi / single을 각각 보고 |
| 초기화 | scratch 기본. warm-start·MediaPipe fine-tuning은 별도 실험군 |
| seed | 42, 123, 2026. split은 seed마다 다시 나누지 않음 |
| 예산 기본안 | AdamW, lr 3e-4, weight decay 1e-4, 최대 60 epoch, patience 10, clipping 1.0 |
| 기타 | FP32, augmentation·scheduler 없음, 공통 CTC loss·sample 정규화·greedy 선택 기준 |
| decoder | 기본 greedy. beam width 10 대조는 같은 decoder 설정끼리 별도 비교 |

모델별 width/layer/graph/bidirectionality는 다를 수 있다. 동일 parameter 수를 강제하지 않고 실제 크기를 측정한다. 튜닝은 같은 trial 수·예산을 부여하고 실패 run·실제 epoch·optimizer step·계산 시간도 공개한다. 탐색 후 재학습한 결과는 기본 설정 결과와 구분한다.

**같은 signer·`SEN+signer` 발화 그룹·angle·추출기 변환본이 split을 넘으면 평가를 중단한다.** 정답 OOV token을 삭제해 closed 문장으로 만들지 않는다. `돈`처럼 단일 gloss 발화에만 있는 라벨이 있으므로 학습에서 single을 일괄 제거하지 않는다.

TCN/ST-GCN 설계서에는 REAL17/18 keypoint 미확보가 기록돼 있다. 실행 에이전트가 다시 확인하고, 부족하면 train/val 파일럿까지만 수행한다. 파일럿을 최종 test로 표기하지 않는다. 정식 manifest에는 test source 후보까지 고정하되, test feature 생성·추론은 protocol 동결 후 수행한다.

### 2.3 provenance와 모집단

`inventory.jsonl`에는 원천 후보·OOV·source 누락·QA 제외를 보존하고, 공통 `sentences.jsonl`에는 사전 규칙으로 선택한 평가 대상을 고정한다. 모델별로 실패 표본을 제거해 평가 대상을 바꾸지 않는다.

필수 hash는 vocabulary bytes/ID map, manifest, split별 `(sample_id, feature_sha256)` 집합, source/annotation receipt, 전처리/시간 정책, architecture config, checkpoint, decoder config, metric version, 최종 protocol이다. 파일 경로만 같다는 사실로 동일 데이터를 판정하지 않는다. 데이터 hash는 모델 종류와 무관하게 같아야 한다. 기존의 BiLSTM 이름을 포함한 pipeline version은 입력 전처리 version과 architecture version을 분리하는 방향으로 정리한다.

누락·OOM·timeout·nonfinite·품질 거부는 sample ID와 원인을 남긴다. 정식 모델 비교의 입력 장애·OOM·timeout은 run을 실패로 표시하고 정상 결과만의 순위를 확정하지 않는다. 서비스의 정상적인 거부 응답은 전체 요청 성공률/거부율을 따로 보고, recognition 품질 평가에서는 빈 예측으로 채점하여 정답 삭제가 반영되게 한다. feature 자체가 없어 추론할 수 없는 원천 후보는 coverage 손실로 보고한다.

## 3. Macro F1: 문장 gloss 배열의 정렬 기반 평가

### 3.1 고립 단어 F1과 구별한다

이 태스크는 한 clip에 class 하나를 붙이는 문제가 아니다. 길이가 다른 **reference gloss 배열과 predicted gloss 배열**을 비교한다. 한국어 문자열로 합친 뒤 어절 단위로 나누거나, gloss를 set으로 만들어 반복·순서를 지우지 않는다. `차내리다`, `단말기터치`는 각각 한 token이다.

주 지표명은 `aligned_token_macro_f1_ref_supported`다. 문장별 F1의 평균이나 CTC frame F1로 대체하지 않는다. 문장 순서 오류를 함께 판단하도록 **corpus gloss WER·S/D/I·sentence exact match**도 필수로 보고한다.

### 3.2 CTC decoding과 alignment

1. output length까지 frame별 argmax를 구한다(greedy 기준).
2. **경로상 연속 중복을 병합한 뒤 blank를 제거**한다. `[g,g,blank,g] → [g,g]`이며 최종 배열에서 다시 중복 제거하지 않는다.
3. 각 문장 reference/hypothesis에 unit-cost Levenshtein alignment를 적용한다. match 비용 0, substitution/deletion/insertion 비용 1이다.
4. 같은 token이면 diagonal match를 택한다. 불일치에서 동일 최소 비용이면 **substitution → deletion → insertion** 우선순위를 쓴다. 기존 `sequence.py::edit_alignment` 정책을 유지하며 새 scorer version으로 고정한다.
5. 같은 alignment를 WER·F1·recall·confusion 모두에 사용한다. 각 지표가 서로 다른 정렬을 다시 선택하지 않는다.

정렬별 집계는 다음과 같다. TP/FP/FN은 **전체 평가 문장을 먼저 합산**한다.

| alignment | gloss별 집계 | confusion (행=정답, 열=예측) |
|---|---|---|
| match g→g | TP[g] += 1 | C[g,g] += 1 |
| substitution g→h | FN[g] += 1, FP[h] += 1 | C[g,h] += 1 |
| deletion g→∅ | FN[g] += 1 | C[g,∅] += 1 |
| insertion ∅→h | FP[h] += 1 | C[∅,h] += 1 |

`∅`는 채점용 epsilon이다. CTC blank와 다르며 macro 평균에 넣지 않는다. confusion은 closed 기준 **51×51(50 gloss+epsilon)**이고 ID 순서를 metadata에 기록한다. blank가 decode 후 예측 배열에 남으면 오류다.

### 3.3 수식·0 나눗셈·평균에 들어갈 라벨

```text
support_g   = TP_g + FN_g                    # reference token 수
predicted_g = TP_g + FP_g
precision_g = TP_g / (TP_g + FP_g)
recall_g    = TP_g / (TP_g + FN_g)
F1_g        = 2TP_g / (2TP_g + FP_g + FN_g)

V_ref = {g ∈ 고정 어휘 | 해당 scope의 reference support_g > 0}
aligned_token_macro_f1_ref_supported = mean(F1_g for g in V_ref)
aligned_token_macro_f1_fixed50_zero  = sum(F1_g, undefined→0 for g in 전체 50개) / 50
```

주 macro는 TCN 설계서의 **reference-supported 라벨** 기준을 채택한다. ST-GCN 문서의 supported-label 표현도 이 정의로 통일하여 예측 유무에 따라 평균 참여 라벨이 달라지는 일을 막는다. `V_ref`는 같은 scope의 같은 reference에서 생성하므로 모델·seed 사이에 같아야 한다.

- support>0이고 한 번도 맞추지 못했으면 F1=0, recall=0이다. 낮은 성능을 N/A로 제외하지 않는다.
- predicted=0이면 precision은 N/A(`null`)로 저장한다. support>0이면 F1은 직접 수식으로 0을 얻는다.
- support=0이면 recall은 N/A다. FP>0이면 F1=0이며 `unsupported_prediction_count`에 FP를 남긴다. 주 macro에는 들어가지 않지만 fixed50 macro·삽입/치환·WER에는 반영된다.
- support=predicted=0인 gloss는 F1=N/A다. fixed50 보조 지표에서만 0으로 처리한다.
- 평가 문장 0개 또는 V_ref가 비면 주 macro/WER는 `null`과 `no_evaluable_samples` 상태를 반환한다. 0점/1점 성공 결과를 만들지 않는다.
- JSON에는 NaN/Infinity를 쓰지 않는다. 지표는 0~1 실수, 화면의 % 변환은 표시 계층에서만 한다.

macro는 **클래스별 F1의 산술 평균**이다. macro precision과 macro recall을 구한 뒤 조화평균한 값과 다르다. 일반 F1 수식·macro/zero-division 옵션은 [scikit-learn 공식 문서](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)를 참고하되, **문장 edit alignment와 V_ref 정의는 이 프로젝트 계약**이다. scikit-learn을 새 런타임 의존성으로 추가할 필요는 없다.

### 3.4 수기로 확인할 기준 예제

어휘를 `{A,B,C}`로 줄인 scorer fixture다. 실제 성능 수치가 아니다.

```text
sample 1: reference [A,B,A], prediction [A,C,A]
sample 2: reference [B,C],   prediction [B]
sample 3: reference [A],     prediction [A,C]

A: TP=3, FP=0, FN=0 → F1=1
B: TP=1, FP=0, FN=1 → F1=2/3
C: TP=0, FP=2, FN=1 → F1=0
V_ref={A,B,C}; Macro F1=(1+2/3+0)/3=5/9
S=1, D=1, I=1, N=6; corpus WER=3/6=0.5; exact match=0/3
```

추가 필수 fixture는 다음과 같다.

| 입력/조건 | 기대 결과 |
|---|---|
| ref `[A,A]`, hyp `[A,A]` | TP_A=2, F1=1. 반복을 한 번으로 줄이지 않음 |
| ref `[A,B]`, hyp `[]` | D=2, supported macro=0 |
| ref `[A,B]`, hyp `[B,A]` | S=2인 tie 경로, TP=0, macro=0, WER=1 |
| ref `[A]`, hyp `[B]`, 전체 어휘 `{A,B,C}` | 주 macro=0, V_ref={A}, B의 FP=1, C는 N/A, fixed3=0 |
| ref `[A]`, hyp `[A]`, 전체 어휘 `{A,B,C}` | 주 macro=1, 참여 1개, fixed3=1/3 |
| ref `[A]`, hyp `[A,B,B,B]` | I=3, WER=3. 1로 자르지 않음 |
| CTC `[A,A,0,A]` | decode `[A,A]` |
| 유효 output length=1, padding logits에 B가 많음 | 첫 유효 frame만 decode |

### 3.5 scope와 보조 보고

- `closed_all`, `closed_multi`(reference 길이≥2), `closed_single`을 구분한다. 각 scope의 참여 gloss 목록·개수·문장/token 수·TP/FP/FN·per-gloss F1/recall을 저장한다.
- 주 표에는 `closed_multi` F1과 WER를 함께 두고, `closed_all` 결과를 별도 열 또는 표로 제공한다. single의 성공이 연속수어 성능을 가리지 않게 한다.
- full-domain 평가에서는 원문 OOV reference를 남기고 full WER·OOV 비율을 보고한다. 주 closed F1과 합치지 않는다. 추가 full-domain in-vocabulary F1을 산출할 경우 OOV→known 치환은 known의 FP로 계산하고 OOV 분석을 따로 보존한다.
- signer·angle·source·T 구간·gloss 길이·희소 라벨별 결과, 핵심 혼동쌍과 support를 제공한다. 동일 SEN의 반복 촬영 수를 독립 문맥 다양성으로 해석하지 않는다.
- corpus WER는 `(ΣS+ΣD+ΣI)/ΣN`이며 문장별 WER의 단순 평균과 다르다. exact match는 순서·길이·반복까지 같은 배열 비율이다.

## 4. Inference Latency: 측정 범위를 먼저 고정한다

### 4.1 세 가지 정상 실행 지연과 cold-start

| metric | 시작→끝 | 포함/제외 |
|---|---|---|
| `model_only_ms` | 입력이 필요한 장치/메모리에 준비됨→forward 출력 완료 | encoder+CTC head, 모델 내부 reshape/graph/mask/길이 처리 포함. 외부 feature 제작·입력 전송·decode 제외 |
| `recognition_ms` | host RAM feature 준비→gloss 배열 완성 | 필요한 device 전송·forward·logits CPU 복사·CTC decode 포함. 모델 load·disk read·feature 제작 제외 |
| `session_e2e_ms` | 사용자 종료 이벤트 수신→응답 직렬화 완료 | 남은 landmark 추출·feature 제작·큐 대기·recognition·직렬화 포함. 수행 중 촬영 시간은 별도 |
| `cold_start_ms` | 새 process에서 load 시작→첫 인식 완료 | checkpoint/export load·runtime 초기화·첫 forward/decode. warm 결과와 별도 |

model-only의 lengths 등은 runtime 계약에 따라 CPU에 있어야 할 수 있다. 그 계약대로 준비하고 forward 내부에서 발생하는 전송은 측정에 남긴다. 공통 adapter의 reshape/contiguous가 실제 추론에 필요하면 모델마다 임의로 시간 밖으로 빼지 않는다.

session 측정은 서비스 서버 경계를 기본으로 한다. 클라이언트 화면 반영·네트워크 왕복을 포함하려면 `client_e2e_ms`를 별도로 계측하고 경계·시계 정합성을 기록한다. 원천 영상이나 서비스 계측이 없으면 session 값은 **미측정/null**로 둔다. RAM NPZ 추론 시간을 end-to-end로 바꿔 부르지 않는다.

### 4.2 기본 실행 규약

1. **batch=1, 동시 요청 1, FP32**를 기본으로 한다. `model.eval()`과 `torch.inference_mode()`를 모두 적용한다. inference mode만으로 eval 상태가 설정되지 않는다([PyTorch 공식 설명](https://docs.pytorch.org/docs/2.9/generated/torch.autograd.grad_mode.inference_mode.html)).
2. 같은 물리 장치·OS·Python/Torch/NumPy·CPU intra/inter-op thread 수·GPU driver/runtime·전원 조건을 기록한다. CPU/GPU 결과는 서로 다른 표로 보고한다. `auto`는 실제 resolved device를 저장하고, 공식 비교에서는 지정 장치 불가 시 조용히 CPU로 대체하지 않는다.
3. eager FP32를 공통 baseline으로 한다. TorchScript/ONNX/compile/FP16/INT8는 runtime·precision별 별도 실험군이며 **같은 산출물로 품질도 재평가**한다.
4. model/checkpoint load·NPZ read·receipt/hash 검증·공통 입력 준비는 model-only/recognition timer 밖에서 한다. 실제 서비스가 요청마다 해당 작업을 하면 session 측정에 포함한다. 전체 feature를 한꺼번에 RAM에 올릴 필요 없이 같은 sample 하나를 준비하고 측정할 수 있다.
5. 기준 문장 집합·순서·길이 구간별 **warmup 20회**, 그 뒤 **100회 이상 측정**을 고정한다. 같은 process 안의 구간별 warmup도 횟수를 기록한다. warmup은 통계에서 제외한다.
6. 장치별 새 process에서 모델을 하나씩 실행한다. 다른 학습/추론 부하를 제거하고, 모델 순서는 사전 고정된 순환 순서로 바꿔 **3회 독립 process 반복**한다. 다른 모델을 동시에 실행하지 않는다.
7. 매 요청 `sample_id,T,Tout,repeat_id,process_id,범위,latency_ms,status` 원시 기록을 남긴다. 측정 중 파일 저장/로그 출력은 timer 밖에서 한다.
8. timeout/OOM/error를 빠른 정상값으로 넣거나, 느린 정상값을 사후 outlier로 삭제하지 않는다. 환경 장애 재측정은 원본 기록·이유를 남기고 같은 조건의 전체 비교 블록을 다시 측정한다.

warmup/반복 수는 연구의 기본 프로토콜이며 라이브러리 보장값이 아니다. 아주 긴 문장으로 비용이 큰 경우 축소한 횟수와 불확실성을 공개하고, 100회 규약을 충족한 정식 지연 결과와 구분한다.

### 4.3 길이 목록과 지연 통계

`latency_samples.json`에 사전 선택한 문장 ID·feature hash·T·관측 fps·duration·bucket·실행 순서를 고정한다. reference 정답 내용은 시간 측정 함수에 주지 않는다.

- val의 실제 입력 T 분포로 short/medium/long 경계를 정한다. 예: P50/P95 경계로 `T≤P50`, `P50<T≤P95`, `P95<T≤지원 최대 T`. 수치 경계·quantile 방법을 저장하고 test에서도 그대로 쓴다.
- 각 구간은 가능하면 **20개 이상의 서로 다른 실제 문장**을 포함한다. 부족하면 전부 사용하고 unique 수를 표시한다. 같은 한 문장의 100회 반복을 100문장 성능으로 해석하지 않는다.
- 긴 문장·최대 지원 길이를 별도 stress 항목으로 포함한다. synthetic 입력은 시간/메모리 진단용으로 구분하고 실제 문장 지연을 대신하지 않는다.
- 구간별 p50/p95/mean/std/max·unique 문장 수·측정 수·실제 T의 p50/p95/max·오류 수를 기록한다. percentile은 예를 들어 `numpy.percentile(..., method="linear")`로 고정한다.
- 전체 p95는 **실제 평가 집합 분포의 요청 기록**에서 구한다. 길이 구간을 같은 횟수로 oversampling한 데이터는 `balanced_panel`이라고 표시하고 서비스 전체 p95로 쓰지 않는다. 표본 가중치가 있으면 정의와 별도 지표명을 남긴다.
- batch=16의 지연을 16으로 나눈 값은 요청 latency가 아니다. batch throughput과 QPS·동시성 부하 실험은 별도 표로 둔다.

### 4.4 CPU/GPU 타이머 구현 기준

CPU는 `time.perf_counter_ns()` 차이를 ms로 변환한다. CUDA는 비동기 실행을 고려해 **선택한 device를 시작 직전과 종료 직전에 synchronize**한 wall time을 기본으로 사용한다([PyTorch synchronize 문서](https://docs.pytorch.org/docs/2.9/generated/torch.cuda.synchronize.html)).

```python
# 측정 범위 예시이며, 실행 가능한 신규 CLI 구현을 뜻하지 않는다.
# CPU thread 설정, model.eval(), 입력 준비, warmup은 별도 선행.
def timed_ms(fn, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter_ns()
    result = fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return result, (time.perf_counter_ns() - start) / 1_000_000

with torch.inference_mode():
    logits_and_lengths, model_ms = timed_ms(
        lambda: forward_adapter(prepared_device_inputs), device)
    predicted_glosses, recognition_ms = timed_ms(
        lambda: recognize_from_host(host_features, host_lengths), device)
```

두 범위는 별도 forward 요청으로 측정하는 예시다. model timer에서 얻은 logits를 recognition timer에 재사용하여 forward 시간을 누락하지 않는다. CUDA event를 추가 사용하면 `gpu_kernel_ms`로 따로 보고한다. event만으로 CPU decoder·host overhead가 포함된 recognition 지연을 대신하지 않는다.

각 process에서 통계를 먼저 산출하고 **process별 p95 3개와 그 median/range**를 보고한다. process 간 p95의 평균을 전체 요청 p95라고 부르지 않는다. 모델 seed별 checkpoint 차이도 기록하고, 세 seed 중 빠른 하나만 골라 대표 지연으로 삼지 않는다. 배포 seed는 validation 또는 사전 seed 정책으로 정한다.

### 4.5 세션 측정·cold-start·메모리

종료 이벤트 시점에 어디까지 landmark/feature가 만들어져 있는지 정책을 맞춘다. 한 모델은 사전 feature 완성 상태, 다른 모델은 원본 영상 상태로 시작하면 같은 session 비교가 아니다. 원본을 종료 후 일괄 처리하는 경로와 촬영 중 추출하는 경로는 별도로 보고한다. 모델 cache/상태가 있으면 요청 간 초기화 범위를 명시한다.

cold-start는 새로운 process에서 최소 3회 측정하고 OS page cache가 warm인지 알 수 없으면 그대로 명시한다. 관리자 권한으로 cache를 비우는 동작은 필수가 아니다. warm percentile에는 섞지 않는다.

메모리는 새 process의 baseline RSS·load 후 RSS·측정 peak RSS를 구분한다. Linux `ru_maxrss`는 process 전체 high-water mark이므로 load 이후 peak인 것처럼 해석하지 않는다. CUDA는 warmup 후 peak counters를 reset하여 allocated/reserved peak를 기록한다. RAM/VRAM 값에는 입력·activation·runtime 비용이 있어 Model Size와 별도다.

기본안은 eager·동시 요청 1의 측정이다. streaming을 추가하면 lookahead·emission/commit 지연·cache 메모리를 새 계약으로 평가한다. 문장 종료 후 1초와 매 프레임 확정 인식은 다른 요구사항이다.

## 5. Model Size: parameter 수와 실제 배포 파일을 함께 잰다

### 5.1 필수 항목과 단위

| 항목 | 측정 방법·의미 |
|---|---|
| `registered_parameters` | 현재 학습 wrapper에 등록된 전체 고유 parameter의 numel 합 |
| `trainable_parameters` | 측정 시점 `requires_grad=True`인 고유 parameter의 numel 합. 동결 상태/epoch 명시 |
| `active_inference_parameters` | 실제 문장 encoder+CTC head에서 사용하는 고유 parameter의 numel 합. 동결 encoder도 포함 |
| `parameter_tensor_bytes` | 활성 parameter의 `numel()*element_size()` 합, 실제 dtype 반영 |
| `persistent_buffer_bytes` | 활성 추론 경로에 필요한 persistent buffer의 tensor bytes. graph adjacency·running stats 등 |
| `inference_weights_bytes` | optimizer 없는 활성 추론 weights 파일의 실제 파일 크기 |
| `export_artifact_bytes` | TorchScript/ONNX 등 실제 export 파일 bytes |
| `deployment_package_bytes` | export·외부 tensor 파일·어휘·graph·전처리/decoder metadata 등 필수 파일의 실제 bytes 합 |
| `training_checkpoint_bytes` | best/last checkpoint 각각의 실제 bytes. optimizer·RNG·미사용 head가 포함될 수 있어 별도 |

**주 크기 표에는 active parameter 수와 FP32 동일 형식 deployment package MiB를 함께 둔다.** parameter는 정수 개수와 `M=10^6` 표시를 병기하고, 파일은 `bytes / 1024**2 = MiB`로 변환한다. MiB와 MB(`10^6 bytes`)를 혼용하지 않는다. 압축 archive 크기·컨테이너/runtime 설치 용량은 별도 항목이다.

### 5.2 미사용 head와 frozen parameter 처리

현재 `CTCSignRecognizer`는 checkpoint 호환을 위해 사용하지 않는 단어 head/attention parameter를 보존하고 `requires_grad=False`로 설정한다. 현재 trainer의 `parameter_count=sum(p.numel() for p in model.parameters())`는 **등록된 전체 수**다. 이를 활성 문장 parameter 수라고 그대로 보고하지 않는다.

1. 모델 registry에 `inference_modules()` 또는 동등한 명시적 모듈 목록을 정의한다. encoder·CTC head·graph branch·global branch·fusion을 포함하고 단어 classifier/pooling은 제외한다.
2. parameter 객체 ID로 중복 제거한다. 공유 weight를 두 번 세지 않는다. 특수한 storage 공유/view가 있으면 별도 기록하고 tensor logical bytes와 실제 storage bytes를 구분한다.
3. 동결 encoder도 forward에서 사용하면 active에 포함한다. `requires_grad`나 backward gradient 유무만으로 활성 parameter를 판정하지 않는다.
4. 활성 module에서 persistent buffer를 따로 센다. graph가 parameter가 아니라 buffer라고 해서 배포 비용에서 지우지 않는다.
5. 활성 모듈만 포함한 inference wrapper/export를 만들고, 재로딩 후 여러 B/T에서 원래 모델과 logits·decode를 대조한다.

parameter 수는 문장 T나 batch에 따라 변하지 않아야 한다. activation 메모리는 달라질 수 있다. 같은 구조·어휘·정밀도라면 seed가 바뀌어도 parameter 수는 같아야 하며 파일 bytes는 직렬화 방식에 따라 차이가 있을 수 있다.

### 5.3 실제 파일 크기 측정

- 세 모델 모두 동일 형식·정밀도·최적화 설정의 export를 만든다. 우선 공통 형식은 기존 문장 경로와 같은 TorchScript를 제안한다. eager checkpoint와 ONNX 파일의 크기를 한 열에서 비교하지 않는다.
- 파일별로 `Path.stat().st_size`, SHA-256, 역할·dtype·format/runtime version을 기록한다. 디렉터리 전체를 세어 로그·훈련 checkpoint·예측 파일을 배포 크기에 섞지 않는다.
- ONNX external data가 생기면 본체와 외부 weight 파일을 모두 포함한다. 공통 어휘/전처리 파일도 각 배포에 필요한 총량에는 포함하고, 공통/모델별 소계를 구분한다. symlink/중복 파일 처리 규칙을 고정한다.
- FP32 parameter raw bytes는 대략 `active_parameters*4`지만 buffer·metadata·graph·직렬화 overhead 때문에 파일 bytes와 같지 않다. 이 근사값으로 export 파일 크기를 대신하지 않는다.
- export가 없으면 `export_artifact_bytes=null, status=not_exported`다. 가상의 크기를 채우지 않는다. TCN 문서의 계산상 parameter 수는 구현 후 실제 활성 수와 대조할 참고치다.
- quantization/pruning은 새로운 모델 산출물이다. 같은 평가 집합의 F1/WER·실제 목표 runtime 지연·실제 패키지 bytes를 함께 재측정한다. FP32 품질과 INT8 속도/크기를 조합해 한 모델 결과처럼 보고하지 않는다.

## 6. 공통 결과 형식과 산출물

제안 출력 루트는 `/home/modeep/aaa/sms_server/ai/artifacts/sentence-benchmark-v1/`이다. 기존 318개/49단어 실험 폴더와 분리하고, 이미 완성된 보고서를 덮어쓰지 않는다.

```text
sentence-benchmark-v1/
├─ protocol/        # common contract, model configs, frozen protocol, environment
├─ data/            # inventory, 공통 manifest, vocabulary snapshot, support/coverage
├─ runs/            # {bilstm,tcn,stgcn}/seed-{42,123,2026}
├─ predictions/     # 모델/seed/split/scope별 predictions.jsonl
├─ metrics/         # quality.json, per_gloss.csv, confusion counts/metadata
├─ latency/         # sample panel, raw trials, process별/seed별 요약
├─ exports/         # 배포 산출물과 파일별 size/hash 목록
└─ reports/         # 공통 audit, summary.json/csv/md, 실패 사례
```

### 6.1 결과 필드 계약

아래 필드를 schema로 검증한다. 숫자가 없으면 이유가 있는 `null`을 쓰며, 미측정을 0으로 채우지 않는다.

| 묶음 | 필수 필드 |
|---|---|
| identity | benchmark_contract, metric_version, task, model_name, architecture_version/config_hash, bidirectional/causal, seed, stage, checkpoint_sha256 |
| data | vocabulary bytes/map hash, manifest hash, split, scope, ordered sample IDs hash, reference hash, feature set hash, preprocessing/time policy |
| selection | best_epoch, selection_metric/tie policy, decoder config, validation report hash, tuning budget, diagnostic flag |
| quality | sentences, reference_tokens, V_ref 목록/개수, supported macro, fixed50 macro, WER/S/D/I, exact match, per-gloss TP/FP/FN/support, coverage |
| latency | scope, resolved device, runtime/precision, threads, batch/concurrency, input panel hash, length buckets, warmup/repeats, process/seed별 통계, raw trial hash |
| size | registered/trainable/active counts, tensor/buffer bytes, weights/export/package/checkpoint bytes, artifact file list/hash/format |
| status | completed/failed/not_measured, reason, missing/failed sample IDs, environment/config/protocol hash |

`predictions.jsonl`은 기존 배열 형식을 확장한다. 예측과 reference를 별도 필드에 보존하고 `sample_id`로 1:1 결합한다. 순서가 바뀌어도 ID로 검증하며 중복/누락/추가 ID는 거부한다. logits는 필수 저장물이 아니다.

```json
{
  "sample_id": "fixture-001",
  "reference_glosses": ["여기", "명동", "지하철"],
  "predicted_glosses": ["여기", "지하철"],
  "input_frames": 180,
  "output_frames": 180,
  "signer_id": "fixture-signer",
  "angle": "F",
  "status": "ok"
}
```

이는 schema 설명용 fixture이며 실제 모델 예측이 아니다. 최종 요약에는 모델·seed·scope·runtime마다 quality/latency/size가 **동일 checkpoint/export**에서 나왔는지 검증할 연결 hash가 있어야 한다.

### 6.2 protocol에 동결할 내용

데이터/어휘/시간 정책, 모델 config와 seed 집합, 학습·탐색 예산, checkpoint 선택 규칙, decoder/beam, metric/alignment/zero-division 정책, 평가 scope, latency 장치/runtime/범위/panel/횟수, package 파일 경계, 최종 선택 규칙을 고정한다. seed별 validation으로 선택한 checkpoint hash도 포함한다.

test 전에 이미 알려진 구조·입력 source 목록을 고정한다. test feature 집합 hash는 동결된 manifest/source로 **사전 결정된 절차**를 실행한 후 영수증에 추가할 수 있으나, 성능을 보고 표본·QA·길이 상한을 바꾸면 새 연구가 된다.

## 7. 현재 코드에서 재사용할 것과 개발할 것

아래 경로의 기준은 `/home/modeep/aaa/sms_server/ai/`다. 이 표의 신규 기능은 앞으로 구현할 작업이다.

| 경로 | 현재 확인 상태 | 필요한 작업 |
|---|---|---|
| `src/cv_pipeline/sequence.py` | deterministic edit alignment·WER·CTC decoder 존재 | 같은 alignment로 TP/FP/FN·confusion을 계산하는 공통 scorer 연결, output length 지원 |
| `src/cv_pipeline/metrics.py` | 고립 단어용 square confusion F1 | 문장 epsilon 축/지원 라벨 규칙이 달라 그대로 사용하지 않음. 기존 단어 API 보존 |
| `src/cv_pipeline/evaluate_sequence.py` | BiLSTM 이름, WER·recall, warmup 없는 batch latency | registry 모델명·새 F1·scope·coverage·protocol 지원. 지연 값에 `legacy_batch_no_warmup` 표시 |
| `src/cv_pipeline/train_sequence.py` | BiLSTM 전용, 전체 val WER로 선택, 전체 등록 parameter 수 기록 | 공통 selection/tie policy·모델 registry·활성/등록 수 분리 |
| `src/cv_pipeline/benchmark_sequence.py` | validation history 집계, model_args까지 공통 비교 | 공통 계약/모델별 config 분리, multi 선택, 품질·지연·크기 보고서 연결 |
| `src/cv_pipeline/benchmark.py` | 고립 단어 macro F1 집계 | 문장 benchmark 실행기로 사용하지 않음 |
| `src/cv_pipeline/sentence_runtime.py` | BiLSTM checkpoint loader·provenance | 구조별 loader와 graph hash·공통 forward adapter |
| `src/cv_pipeline/freeze_sequence_protocol.py` | BiLSTM validation/test 동결 | 모델·seed 전체 campaign, metric/latency/size·선택 정책 hash 확장 |
| `src/cv_pipeline/export_sequence.py` | BiLSTM TorchScript, logits-only 출력 | 세 모델 wrapper·output length metadata·활성 모듈만 export·동등성 검증 |
| `src/cv_pipeline/sentence_metrics.py` **신규 제안** | 없음 | 순수 함수 alignment 통계·macro·scope·epsilon confusion·엄격 JSON |
| `src/cv_pipeline/benchmark_sentence_latency.py` **신규 제안** | 없음 | 4절 규약, raw trials·3process·warmup·동기화·실패 기록 |
| `src/cv_pipeline/benchmark_model_size.py` **신규 제안** | 없음 | 활성 모듈 audit·parameter/buffer·실제 파일/package bytes/hash |
| `src/cv_pipeline/prepare_sentence_benchmark.py` **신규 제안** | 모델 설계서에도 예정 | 공통 subset·support·OOV/source/QA coverage·누출 audit |
| `tests/test_sentence_benchmark_metrics.py` **신규 제안** | 없음 | 8절의 채점/집계 테스트 |
| `tests/test_sentence_benchmark_resources.py` **신규 제안** | 없음 | 8절의 timer/size/export 테스트 |

집계 계약은 다음 두 층으로 나눈다.

- **모델 사이에도 같아야 함:** task·데이터/어휘/평가 sample·feature/metric/decoder 계약·stage·seed 집합·학습/탐색 예산. 지연 비교에는 장치/runtime/precision/panel·횟수도 같아야 함.
- **같은 모델 configuration의 seed 사이에 같아야 함:** architecture/model_args/graph/방향성·freeze schedule·전이 source·선택 정책. 다른 configuration은 다른 실험군이다.

전체 `model_args` 동일 검사를 단순 삭제하지 않는다. 모델 간 차이를 허용하되 동일 실험군 내부의 구조 변조는 계속 차단한다. `history`에서 최적 epoch를 재추정하기보다 저장된 best checkpoint와 선택 이력·validation report가 일치하는지 검사한다.

## 8. 다음 AI가 구현할 벤치마크 인수 테스트

이 절은 **향후 구현 시 필수 테스트 목록**이다. 이 문서 작성만을 위해 새 테스트·모델 학습을 실행하지 않는다. 지연의 절대 ms를 일반 CI의 고정 통과값으로 쓰지 않는다.

### 8.1 채점과 데이터 집계

| 테스트 | 통과 기준/잡아낼 오류 |
|---|---|
| 수기 oracle | 3.4절 TP/FP/FN·5/9 macro·0.5 WER와 일치 |
| alignment tie | `[A,B]→[B,A]`가 항상 substitution 2개. scorer 버전·모든 모델에서 동일 |
| 반복/blank/padding | CTC 반복 보존, blank 비출력, output length 밖 logits를 바꿔도 결과 불변 |
| 빈 예측/초과 삽입 | 전체 삭제는 0 F1, WER>1 보존, 길이 다른 배열을 zip으로 잘라 채점하지 않음 |
| 0 support | ref-supported와 fixed50 차이, support0 FP 집계, N/A를 null로 저장 |
| 빈 scope | 0문장/0라벨 scope는 no_evaluable_samples이며 null. 정상 평균에 포함하지 않음 |
| scope/OOV | single/multi 분리, OOV 원문 보존, OOV→known의 FP 보존, closed/full 혼합 거부 |
| ID/feature 검증 | 누락·중복·추가 prediction, 같은 경로의 bytes 변조, 어휘 순서 변경 거부 |
| 누출 | signer/group/angle 변환본의 split 중복, test signer warm-start 거부 |
| seed/예산 | 중복 seed·다른 seed 집합·다른 stage/예산 거부. 서로 다른 architecture는 허용 |
| config | 같은 configuration 내 architecture 변조 거부, best checkpoint와 report 불일치 거부 |
| 추론 독립성 | 같은 feature에서 채점 reference만 바꿔도 predicted_glosses는 동일 |

scorer의 추가 불변식을 검사한다.

```text
Σsupport = correct + substitutions + deletions = N
ΣTP = correct
ΣFN = substitutions + deletions
ΣFP = substitutions + insertions
confusion 전체 합 = correct + substitutions + deletions + insertions
```

위 등식은 full-domain이면 OOV도 포함한 전체 token 공간에서 검사한다. 모델별 값을 따로 맞추려고 정렬 규칙을 바꾸지 않는다. 예측 JSONL에서 지표를 재계산해도 원래 보고서와 같아야 한다.

### 8.2 지연 측정기

- 가짜 clock/forward/decoder로 **warmup 20회가 통계에서 빠지고**, 측정 100회와 각 범위의 함수 호출이 맞는지 검사한다.
- recognition에는 forward·필요 전송·decode가 한 번씩 포함되고, model-only에는 외부 decode·disk I/O·hash 검사가 포함되지 않는지 계측 이벤트로 검증한다.
- CUDA 없는 CI에서는 synchronize 호출 순서/device를 mock으로 검사한다. CUDA runner에서는 실제 batch1 smoke를 별도 수행한다. CPU 결과를 CUDA 성공으로 표시하지 않는다.
- batch≠1 결과를 요청 latency 표에 넣지 못하게 한다. panel/precision/runtime/thread/device 불일치를 집계에서 거부한다.
- 알려진 시간 배열 `[1,2,3,4,5] ms`의 linear p50=3, p95=4.8과 일치한다. warmup·실패·cold-start가 섞이지 않는다.
- timeout/error가 성공 표본에서 조용히 사라지지 않으며 run 상태/실패율에 남는다. 요청 순서를 반복해도 모델 상태가 누적되지 않는지 확인한다.
- 길이 구간 balanced panel과 실제 분포 결과의 이름/집계 경로가 다르고, raw trial에서 process별 요약을 복원할 수 있어야 한다.

CI는 계측의 정확성을 검증한다. 성능 회귀 gate는 동일 장비의 전용 runner·고정 환경에서 설정하고 환경 소음과 반복 변동을 먼저 측정한다. 다른 개발자 PC의 p95를 절대 임계값으로 비교하지 않는다.

### 8.3 모델 크기·export

| fixture | 통과 기준 |
|---|---|
| 활성 `Linear(3,2,bias=True)` + 미사용 `Linear(3,4,bias=True)` | active=8, registered=24. 미사용 head freeze 시 trainable=8 |
| 활성 Linear까지 freeze | trainable=0, active=8 유지 |
| 같은 parameter를 두 경로에서 공유 | 고유 parameter는 한 번만 셈 |
| FP32→FP16 parameter | active count 동일, raw parameter bytes 1/2. 실제 export bytes도 별도 측정 |
| persistent graph buffer 추가 | active parameter 수 불변, buffer/package 크기 증가 기록 |
| 실제 알려진 크기 파일과 외부 weights | stat bytes·파일 합산·MiB 변환·hash 일치. 누락 파일은 실패 |
| 서로 다른 T/B/seed | 같은 구조의 active count는 불변 |
| 미export 또는 실패 | 크기를 0으로 보고하지 않고 not_exported/failed |

eager↔export는 서로 다른 B/T 3종 이상, padding 극단, 반복 token 사례를 검증한다. FP32 초기 logits 허용치는 `atol=1e-5, rtol=1e-4`, 유효 길이의 greedy gloss 배열은 정확히 같아야 한다. 장치/정밀도별 변경은 사유·버전과 함께 동결한다. size audit가 통과해도 export 품질 검증이 실패하면 배포 후보가 아니다.

## 9. 실행 순서와 완료 기준

1. **공통 계약 확정:** 50개 snapshot·ID map·model configuration·selection/tie·seed·학습 예산·기기/runtime·scope를 하나의 설정에 저장한다. 원천·REAL17/18 가용성을 확인한다.
2. **데이터 audit:** inventory와 공통 subset·source/QA 제외·support·signer 누출을 검사한다. 사전 규칙으로 feature를 만들고 세 모델이 같은 hash를 사용하게 한다.
3. **평가기부터 검증:** 3.4절 oracle·8절 집계/timer/size 테스트를 먼저 통과시킨다. 새 모델 forward의 mask/길이·graph 의미 검증은 각 모델 설계서를 따른다.
4. **train/val 파일럿:** 실제 train 10~20문장 overfit·padding/export smoke. diagnostic checkpoint는 정식 test와 집계에서 차단한다.
5. **정식 3모델×3seed:** 동일 데이터·예산으로 학습한다. 공통 multi-gloss val WER/tie 규칙으로 best checkpoint를 저장하고 F1/WER·지원 라벨·coverage를 평가한다.
6. **val 자원 측정:** 같은 checkpoint/runtime로 길이별 batch1 지연·3process 반복·크기/package audit를 수행한다. 배포 형식 변경 시 품질도 재측정한다.
7. **protocol 동결:** 후보·seed·best checkpoint·decoder·목표 장치·지연/크기 한도·선택 규칙을 test 전에 고정한다.
8. **최종 test campaign:** 동결한 모든 후보/seed를 동일 표본에서 평가한다. test 이후 튜닝·threshold/표본 변경은 새 실험으로 분리한다.
9. **요약/오류 분석:** mean±sample std·raw 지연·크기·coverage·critical recall·실패 예측을 함께 보고 선택 근거를 남긴다. MediaPipe/SMS 새 signer 검증은 별도 domain 실험이다.

현재 없는 신규 benchmark CLI를 이미 동작하는 명령처럼 제시하지 않는다. 구현 에이전트는 위 모듈에 parser/schema를 만들고 `--help`·작은 fixture smoke·필수 인수 테스트를 확인한 뒤 **검증한 실제 명령**을 실행 인계서에 추가한다. `train_sequence --model tcn/stgcn` 등은 현재 코드 상태를 다시 확인한 후 사용한다.

## 10. 결과 집계와 최종 선택

### 10.1 seed와 통계

quality는 각 seed에서 corpus 단위로 산출한 뒤 **42/123/2026의 mean±sample std(ddof=1)**를 보고한다. 세 seed 예측을 한꺼번에 합쳐 3배 표본의 한 F1로 만들거나 최고 test seed만 보고하지 않는다. 1seed 결과는 `n=1`로 표시하며 std는 null이다.

같은 문장의 모델 차이는 paired 분석한다. bootstrap을 추가하면 같은 `SEN+signer` 그룹의 angle을 같이 재표집하고 모델 간 같은 추출을 사용한다. 신뢰구간·resampling seed·횟수·집계 방식을 사전 선언한다. Macro F1 bootstrap은 원래 scope의 V_ref를 고정한다. 기본안은 재표집에서 `2TP+FP+FN=0`이 된 라벨만 0으로 처리하고, 나머지는 원래 수식으로 계산하는 것이다. 희소 라벨의 누락 빈도를 함께 보고하고 이 규칙을 bootstrap metadata에 명시한다. 원래 데이터의 point estimate는 3.3절을 유지하며, 재표집마다 참여 라벨 수를 바꾸며 모델 차이를 비교하지 않는다.

test signer가 2명뿐이므로 촬영 그룹 bootstrap은 광범위한 신규 사용자 일반화를 증명하지 않는다. 과거 단어 실험에서 REAL17/18 결과를 확인한 이력과 새로운 SMS signer 평가 필요성도 보고한다.

### 10.2 실측 전 보고서 표

표 제목에 dataset/scope, decoder, eager/export, FP32, device, batch1, latency scope를 반드시 표시한다. 아래는 `closed_multi` 주 표의 틀이며 측정값이 아니다.

| Model | Token Macro F1↑ (n labels) | Corpus WER↓ | Recognition p50/p95 ms↓ | Active params M↓ | Deployment MiB↓ |
|---|---|---|---|---|---|
| BiLSTM-CTC | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 |
| TCN-CTC | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 |
| ST-GCN-CTC | 미측정 | 미측정 | 미측정 | 미측정 | 미측정 |

별도 표에는 closed_all/single·fixed50 macro·핵심 recall·exact match·S/D/I, 길이별 model-only/recognition/session·cold-start·메모리·오류율, registered/trainable counts·export/package 세부 파일 크기를 제공한다. latency 요약은 process p95 median/range와 seed별 원자료를 연결한다. session을 측정하지 않았다면 표에 그 사실을 남긴다.

### 10.3 선택 규칙

문장 태스크의 **WER를 우선** 보되 Macro F1·critical recall로 소수 gloss 실패를 확인한다. 목표 장치의 session p95·메모리·배포 크기 한도를 통과한 후보끼리 품질·비용을 비교한다. F1·latency·MiB의 단위를 임의 가중합해 하나의 점수로 만들지 않는다.

기존 설계의 `val multi WER≤0.30`, `문장 종료 후 session p95≤1초`, `critical recall 0.80 검토선`은 **초기 개발 목표**다. 실측 성능이나 확정된 서비스 합격 기준이 아니다. Model Size 최대 MiB와 F1 허용 하락폭은 현재 정해져 있지 않으므로 실제 배포 조건과 validation 근거로 **test 전에** 정한다. 미확정 한도로 임의의 통과 판정을 만들지 않는다.

예를 들어 WER 0.01 절대 차이를 실용적 동률로 볼지, Macro F1/핵심 recall의 하락을 얼마까지 허용할지 동결한다. 동률 조건을 충족한 후보 중 p95가 낮고 패키지가 작은 후보를 선택할 수 있다. 근거가 부족하면 품질·지연·크기의 Pareto 후보를 제시하고 추가 독립 signer 검증을 진행한다.

완료 확인표:

- [ ] 어휘·sample·feature·split·selection·decoder·metric 규칙이 세 모델에 동일하다.
- [ ] 문장 F1 oracle·CTC 반복·alignment tie·epsilon confusion·0 support가 검증됐다.
- [ ] val에서 선택한 같은 checkpoint의 품질·지연·크기를 hash로 연결했다.
- [ ] batch1·범위별 warmup/반복·길이별·3process raw 지연과 실패 기록이 있다.
- [ ] active/registered/trainable·buffer·실제 export/package bytes를 구분했다.
- [ ] 같은 실험군의 3seed와 공통 계약을 집계기가 검사한다.
- [ ] test 전 동결·coverage·single/multi/OOV·핵심 gloss support를 보고했다.
- [ ] 미측정·파일럿·diagnostic·다른 어휘/도메인 결과를 정식 비교와 구분했다.
- [ ] 최종 선택 또는 추가 검증 이유를 실제 결과로 설명할 수 있다.

## 11. 구현 근거

로컬 구현은 작성 시점의 [sequence.py](/home/modeep/aaa/sms_server/ai/src/cv_pipeline/sequence.py), [evaluate_sequence.py](/home/modeep/aaa/sms_server/ai/src/cv_pipeline/evaluate_sequence.py), [benchmark_sequence.py](/home/modeep/aaa/sms_server/ai/src/cv_pipeline/benchmark_sequence.py), [train_sequence.py](/home/modeep/aaa/sms_server/ai/src/cv_pipeline/train_sequence.py), [export_sequence.py](/home/modeep/aaa/sms_server/ai/src/cv_pipeline/export_sequence.py)를 대조했다. 향후 코드 상태가 달라지면 실제 동작과 차이를 기록한다.

활성 모듈/parameter/buffer enumeration 구현은 [PyTorch Module 공식 API](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Module.html)를 참고한다. 이 문서의 활성 모듈 목록·패키지 경계·지연 반복 수·지원 라벨 평균·합격 정책은 **SMS에서 정한 실험 계약**이며 라이브러리가 자동으로 보장하는 규칙이 아니다. 실제 실행 환경의 버전을 기록하고 API 호환성을 확인한다.
