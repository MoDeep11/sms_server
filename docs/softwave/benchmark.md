# SMS CV 벤치마크와 모델 선정 — Softwave

작성: 2026-12-01. 이번 시연용 선택은 **RTMW-x 384×288 + R5 TCN 97라벨 seed42**다. 기존 고정 평가와 이번 서비스 회귀 검증의 수치를 구분한다.

## 1. 부스에서 사용할 대표 수치

| 항목 | 실측 | 범위 |
|---|---:|---|
| 문장 완전일치 |98.84%|REAL17 문장3015편, RTMW 입력|
| 문장 WER |0.352%|정답9945토큰: 치환13+삭제11+삽입11|
| 문장 token Macro-F1 |0.99626|정답에 등장한 라벨 기준|
| 응급 단어 완전일치 |91.11%|REAL17 단어315편, E49|
| 응급 단어 WER |8.889%|단어315토큰의 치환·삭제·삽입 포함|
| 응급 단어 token Macro-F1 |0.93238|정답에 등장한 E49 라벨 기준|
| 모델 지연 p95 |2.07ms|기존 동결 벤치마크, 문장 특징→모델→greedy decode|
| 모델 파라미터 |999238|추출기를 제외한 수어 인식 네트워크|
| best.pt |4014415bytes /4.01MB|추출기 ONNX229.32MB와 detector101.40MB는 별도|

**이98.84%는 새로운 부스 방문자의 정확도도, 자연어 번역 정확도도 아니다. 2.07ms는 RTMW 추출·JPEG/네트워크·LLM·TTS를 포함한 전체 응답 시간이 아니다.**

## 2. 데이터 분리와 공정한 비교 조건

- Train: REAL01~16 중REAL06·08 제외14명. REAL06은 보정, REAL08은 체크포인트·조건·임계값 선택, REAL17은 고정 Test.
- 공통 Test는 추출기별 동일 UID3330건(문장3015+단어315). 문장3015편은603개 촬영 묶음×5각도이며 독립 문장3015종으로 세지 않는다.
- MP/DW/RTMW는 같은 촬영자의 전체 시퀀스 변형이다. 같은 원본의 다른 추출기를 Train과Test에 나누지 않았다.
- 모든 전체어휘 후보는 동일97 Gloss와 응급E49를 유지한다. 신체 다리는 유효 양성 자료 부재로 미학습이다.
- Test는 후속 실험에서도 반복 사용하는 회귀 평가 자료다. 완전히 새로운 최종 holdout의 의미로 과장하지 않는다.
- 합성 예약 순서는 Train 순서와 분리했지만 Train 원본 조각을 재사용했다. 실제 미학습 순서 카메라 성능과 구분한다.

## 3. RTMW 도입8개 모델의 비교

모두 기존 RTX2080Ti·Torch2.11.0+cu128·FP32·batch8·16epoch·epoch당41924노출로 학습했다. 지연은 batch1의 준비된 특징 입력 기준이며 초기화는 제외했다.

| 조건/모델 | seed | 라벨 | RTMW 문장일치% | 문장WER% | 응급 단어일치% | 문장MacroF1 | p95ms |
|---|---:|---:|---:|---:|---:|---:|---:|
|R0 BILSTM|42|97|97.944|0.654|96.190|0.99388|3.888|
|R1 BILSTM|42|97|97.479|0.804|95.556|0.99454|3.999|
|R2 BILSTM|42|97|97.645|0.845|98.730|0.99382|3.921|
|R3 BILSTM|123|97|96.982|0.995|97.460|0.99126|3.997|
|R3 BILSTM|2026|97|97.081|0.965|97.460|0.99310|4.032|
|R3 BILSTM|42|97|98.375|0.503|98.413|0.99445|3.980|
|R4 BILSTM|42|74|55.622|21.237|97.778|0.86188|3.906|
|R5 TCN|42|97|98.839|0.352|91.111|0.99626|2.069|

R0=RTMW 실제+RTMW결합, R1=3추출기 실제+RTMW결합, R2=3추출기 실제+DW/RTMW결합, R3=R2+공유 localCTC0.1, R4=R2의74라벨 축소, R5=R2의TCN. R4는 전체 문장Test에 어휘 밖 정답이 있으므로 낮은 점수에 그 오류가 포함된다.74라벨 하위집합 점수만으로97라벨 모델보다 우수하다고 비교하지 않는다.

RTMW 도입 단계의 TCN은 seed42 한 번이며 TCN3seed 통계가 아니다. R3만42·123·2026 재확인이 있다. 앞선 TCN/BiLSTM/ST-GCN 비교는 이전 데이터·어휘·학습 단계의 기록으로 남겨두고 이번97라벨 RTMW8개 표와 섞지 않았다.

## 4. 선택한 R5에 추출기만 바꿔 넣은 결과

| 입력 | 문장일치% | 문장WER% | 단어일치% | 단어WER% |
|---|---:|---:|---:|---:|
|mediapipe|98.541|0.442|86.984|13.016|
|dwpose|96.650|1.016|88.571|11.746|
|rtmw|98.839|0.352|91.111|8.889|

이 표는 같은 혼합학습 R5에 공통 원천의 추출기별 특징을 넣은 결과다. RTMW가 모든 모델·장소에서 항상 우수하다는 일반 결론은 아니다. 기존 main의 YOLOX-L/DWPose 서비스와의 동일 시점 운영 A/B 측정을 완료한 표도 아니다.

## 5. 이번 R5 선정 이유와 한계

사용자가 실제 테스트에서 R5 TCN seed42와 R3 BiLSTM seed123을 좋은 후보로 확인했고, 이번 부스 전환 모델로 R5를 지정했다. R5는 이 표의 RTMW 문장 완전일치율98.839%와 작은 인식 모델·짧은 모델 지연이 장점이다. R3 seed123보다 문장일치가1.857%p 높고 기존 모델 p95는 약절반이다.

반대로 응급 고립 단어는 R3 seed123의97.460%보다 R5의91.111%가 낮다. R2 seed42는98.730%다. 따라서 “모든 지표 최고” 또는 “응급 단어까지98.84%”라고 설명하지 않는다. 기존 자동 REAL08 선정 추천은 R3 조건이었으며, 이번 R5는 사용자의 현장 테스트 피드백과 지정에 따른 서비스 선택이다.

후속 P0~P5는 결합 비율·응급 단어 비율·RTMW 비중·localCTC를 바꿔 학습 중이다. 초기 일부 TCN은 응급 단어일치94.9%대로 개선됐지만 문장 성능에 손실이 있어 이번 기본 모델을 자동 교체하지 않았다. 최종 후속 보고서는 별도다.

## 6. confidence·질문·UNKNOWN 평가

confidence는 해당 R5/RTMW의 REAL06 자체 보정, 임계값은REAL08에서 정한다. 관절 score와 구분한다. 원래 고정 Test에서 문장 confidence의 Brier는 raw0.016497→보정0.014352, ECE10은0.014130→0.006930이었다. 이는 문장+단어3330건 합친 평가이고 새 웹캠의 보정 보장을 뜻하지 않는다.

질문 평가는 원래 고정 Test의 유효3015건 중양성80건에서 보정 precision0.9146·recall0.9375·F1 0.9259였다. 적은 양성 수와 촬영 조건의 영향을 함께 설명한다. 얼굴 부족/기능off는 질문false가 아니라 null이다.

weak gap UNKNOWN은 자동 원본 라벨 공백과의 frame F1 0.88184였다. 사람이 검수한 차렷·일상 동작 Test가 아니며 새로운 무의미 동작 인식 성능으로 사용할 수 없다. CTC blank와 보조 UNKNOWN은 별개이고, 현재 추론은 보조 UNKNOWN을 직접 필터로 사용하지 않는다.

## 7. 이번 서비스 교체의 실측 검증

- 고정 REAL17 **3330건 전체**: 새 서비스 NativeSession의 Gloss가 기존 평가와 모두 일치했다.
- 재추출 참조 구현과 동일 JPEG 입력으로 문장1편·단어2편에서 각24프레임, 총72프레임을 비교했다. 같은 RTMW/YOLOX-M 해시와 RTMLib0.0.16을 사용했다.
- 관측 마스크 일치와 좌표·점수·특징 오차를 기록했다. CUDA 실행 간 미세한 수치 오차를 허용한 검증이며 모든 환경에서 bitwise 동일하다는 주장이 아니다. 좌표 허용0.001px, score rtol1e-5/atol1e-6를 사용했다.
- 검사 결과와 실제 최대 오차는 `../../ai/sign_recognition/results/rtmw-verification.json`에 있다.

| 이번 측정 | 표본 | p50ms | p95ms | 범위 |
|---|---:|---:|---:|---|
|RTMW 추출|63|38.710|74.840|YOLOX-M+RTMW+adapter; shared GPU with active training, JPEG decode excluded; not capacity benchmark|
|Native SDK|3330|2.769|4.214|synchronized features+quality through SDK; shared GPU, no extraction/network/LLM|

위 추출 표본은 짧은 실행 검증이며 지속 유입15fps나8스트림 부하 시험이 아니다.15fps의 프레임당 예산은66.7ms다. p50/p95와 처리 대기열을 함께 보고 목표 장비의 부스 촬영으로 다시 점검한다. 기존2.07ms와 이번 SDK 수치는 측정 코드·실행 시점·포함 범위가 달라 직접 개선율을 계산하지 않는다.

검증 환경: torch=2.11.0+cu128, onnxruntime=1.18.0, opencv=4.11.0, numpy=1.26.4, gpu=NVIDIA GeForce RTX 2080 Ti.

실제 로컬 gRPC smoke는 REAL01 학습 원본 ‘학교→가다’ **65프레임**으로 수행했고 `['학교', '가다']`를 반환했다. preview9회, FLUSH·질문off 경로도 통과했다. 이것은 학습 원본1편의 실행 검증이며 새로운 촬영 정확도가 아니다.
FLUSH 왕복은 13.376/13.743ms였다. replay가 프레임 처리 완료를 기다린 뒤 FLUSH하므로 이 값은 영상 전체 처리시간이나 사용자 종료→음성까지의 지연이 아니다.

## 8. 검증 상태와 남은 운영 점검

| 항목 | 상태 |
|---|---|
|RTMW/DWPose/native15/quality/proto/AI→CV 회귀49개|통과|
|정확한 가중치·프로필·어휘 SHA|로컬 검증 통과|
|실제 RTMW CUDA와 gRPC 경로|통과|
|REAL17 전량 모델 출력 회귀|3330/3330 일치|
|새 Docker 이미지 빌드/Health|**미검증: 현재 계정의 Docker 데몬 접근 권한 없음, sudo도 비밀번호 필요**|
|Docker 환경 ORT1.20/Torch2.9.1 호환|**미검증: 위 로컬 실측은ORT1.18/Torch2.11 환경**|
|운영 프론트→백엔드→LLM→TTS|**미검증: CV 단독 경로와 구분**|
|독립 부스 웹캠/혼잡·가림·조명 Test|**추가 필요**|
|1/2/4/8스트림 지속 부하|**미검증**|

현재 상태는 코드·로컬 CV 통합 검증·문서 준비다. 위 운영 항목이 끝나기 전에 운영 배포·전체 시연 검증 완료라고 표현하지 않는다. 단일 영상의 높은 confidence만으로 성공률을 주장하지 않는다.

## 9. 재현·측정 방법

자산 준비와 실행은 [architecture.md](architecture.md)의 명령을 사용한다. 신뢰도·질문off까지 실제 RTMW factory로 검사하려면 다음을 실행한다.

```bash
export PYTHONPATH="$PWD/ai/src:$PWD/ai"
python -m pytest ai/tests/test_rtmw_extractor.py ai/tests/test_rtmw_quality_stream.py \
  ai/tests/test_rtmw_native_inference.py ai/tests/test_native15_handoff.py \
  ai/tests/test_dwpose_extractor.py ai/tests/test_proto_contract.py ai/tests/test_sign_service_client.py
python ai/scripts/smoke_cv_service.py --extractor rtmw --device cuda \
  --video /path/to/clip.mp4 --output /tmp/rtmw-smoke.json
```

외부 AI proto 검사에는 기존 generate_proto 절차의 바인딩이 필요하다. CV proto는 변경하지 않았다. smoke 출력은 기존 파일과 다른 경로를 쓴다.

부스 최종 평가는 준비된 원본 영상과 새 카메라 촬영을 분리하고, 정답 Gloss·새 촬영자·조건·세션ID·입력fps·장치·checkpoint/profile SHA를 남긴다. 정상 문장, 응급 단어, 새 순서, 반복 단어, 차렷 시작/끝, 비수어 동작, 손 가림·주변 인물·조명 변화를 나눠 WER·문장일치·오출력·처리 지연을 기록한다. 배포를 위해 찍은 검증 영상으로 조건을 계속 고른 뒤 같은 점수를 독립 최종 Test라고 보고하지 않는다.

## 10. 결과 파일과 근거

- `ai/sign_recognition/results/rtmw-benchmark.csv`: 기존8후보·추출기별 실제 Test와 별도 합성 진단.
- `ai/sign_recognition/results/rtmw-metrics.json`: 선택한R5의 상세 지표와 calibration 평가.
- `ai/sign_recognition/results/rtmw-config.json`: 학습 설정·모델 인자·어휘·환경·입력 감사.
- `ai/sign_recognition/results/rtmw-verification.json`: 이번 코드의 수치 일치·3330건 회귀·속도·검증 범위.
- `ai/config/cv-deployment.json`: 배포 파일명·SHA·출처·고정 추출 조건.
- 이전 `benchmark.csv`/legacy 선택 기록은 과거50라벨 모델의 기록으로 유지하며 이번97라벨 모델 수치와 구분한다.

WER=(치환+삭제+삽입)/정답토큰, 문장 완전일치=전체 Gloss 배열 일치 문장/전체문장, MacroF1=정답에 등장한 라벨별 정렬tokenF1 평균이다. 정확도·신뢰도·질문F1·관측률·지연은 서로 다른 지표다.

## 11. 결정적 참조 비교 보완

동일 RTMLib0.0.16·동일 가중치의 CPU 세션에서 문장1편·단어2편의 첫 JPEG를 비교해 전체 detector→pose→tracker→mapping 좌표·마스크·원점수의 bitwise 일치를 확인했다. 별도 GPU 세션 반복에서는 raw score 최대0.00244, 좌표0.000122px 수준의 차이도 관측했다. 따라서 GPU의 매 실행마다 모든 원점수가 bitwise 동일하다고 주장하지 않는다. 이는 모델의 고정 특징3330건 Gloss 회귀 검사와 별개다.

## 12. 학습 부하를 제거한 부스 단일 스트림 측정

학습을 잠시 정지하고 자동 재개하며 같은 RTX2080Ti에서 RTMW+R5를 실행했다. 문장1편·단어2편 전체193프레임 중 각 앞5프레임을 제외한 **178프레임** 추출 p50 **45.991ms**, p95 **46.883ms**, 평균 **45.992ms**였다. 이 조건의 p95는15fps 프레임 예산66.7ms 안이다. JPEG encode/decode·디스크 읽기·초기화는 추출 지연에서 제외했다.

세 영상에서 각각 학교→가다, 목, 통증을 출력했다. 모두 REAL01 Train 원본이므로 새로운 촬영 정확도는 아니다. 첫 모델 호출은 CUDA 초기 준비까지 포함해 약198ms였고, 이후 두 단발 호출은 약3.0/5.5ms였다. 이3회 호출을 p95 모델 벤치마크로 사용하지 않는다. 부스 시작 전 같은 설정으로 워밍업한다.

학습과 함께 실행한 초기 측정은 추출 p95 약105.7ms였다. 시연 중 학습이 같은 GPU를 경쟁하면 단독 측정 성능이 유지되지 않을 수 있다. 학습·시연의 GPU 사용 시간을 분리하고, 지속 부하·혼잡 장면·운영 Docker는 따로 확인한다.
