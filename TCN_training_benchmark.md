# TCN 문장 gloss 학습·벤치마크 실행 기록

- 시작일: 2026-10-23 (Asia/Seoul).
- 상태: **실행 중**. 최종 학습·test·벤치마크 완료 결과가 아니다.
- 보존 커밋: `e7d0cdb`; 구현 커밋: `be55439`.
- 기존 모델 33개를 hash로 기록하고 BiLSTM best 3개를 별도 복사했다. 기존 코드·모델·데이터·완료된 BiLSTM 결과를 삭제하거나 덮어쓰지 않는다.
- 실제 자연 문장 20개 diagnostic overfit에서 train gloss WER=0을 확인했다. 이는 validation/test 성능이 아니다.
- 전체 AI 회귀 테스트 **92개 통과**. BiLSTM/TCN epoch 재개 동등성 검사와 padding·CTC·동적 길이 export 검사를 포함한다.

이번 모델은 문장 전체 `[T,465]`를 입력받는 non-causal TCN-CTC다. hidden=256, 6 residual blocks, kernel=3, dilation=1/2/4/8/16/32, RF253, frame-wise LayerNorm, dropout .3, 50 gloss+blank를 사용한다. 최종 출력은 순서와 반복을 유지하는 한국어 표기 gloss 배열이다.

기존 BiLSTM과 같은 정면 F·50개 ID map·manifest·feature를 사용한다. Train은 8,262개(REAL01~16 중 06/08 제외), validation은 1,181개(REAL06/08), test는 1,187개(REAL17/18)다. Seeds=42/123/2026, scratch, AdamW lr 3e-4/weight decay 1e-4, batch 16, 최대 60 epoch, patience 10, FP32, augmentation·scheduler 없음으로 고정했다. Best 선택은 multi-gloss val WER → 전체 val WER → 이른 epoch다.

정식 학습 후 validation·Macro F1/WER·실제 TorchScript 크기·독립 3 process의 batch=1 model-only/recognition latency를 측정한다. Checkpoint·decoder·seed 정책을 동결한 뒤 test를 수행하고, 같은 배포 artifact로 유효 validation/test 전체의 gloss 배열 일치를 확인한다. 기존에 알려진 불완전 test 원천 1개는 삭제하지 않고 동일한 빈 출력 정책으로 채점한다. Session E2E·MediaPipe·의료 도메인 성능은 이번 source-backed benchmark의 측정 범위에 포함되지 않는다.

실행 상태와 로그:

- 독립 실행 작업: `sms-tcn-campaign-20261023.service`.
- [현재 상태](/home/modeep/aaa/sms_server/ai/artifacts/sentence-tcn-benchmark-v1/protocol/status.json)
- [고정 계약](/home/modeep/aaa/sms_server/ai/artifacts/sentence-tcn-benchmark-v1/protocol/common-contract.json)
- 실행기: [run_sentence_tcn_campaign.py](/home/modeep/aaa/sms_server/ai/scripts/run_sentence_tcn_campaign.py).
- 결과 루트: `/home/modeep/aaa/sms_server/ai/artifacts/sentence-tcn-benchmark-v1/`.
- 공통 데이터(기존 경로 보존): `/home/modeep/aaa/sms_server/ai/artifacts/sentence-benchmark-v1/data/`.

완료 시 실행기가 이 문서를 실제 seed별 품질·속도·크기·평균/표준편차와 검증 결과로 갱신한다. 현재 확인되지 않은 성능 값을 예측해서 채우지 않는다.
