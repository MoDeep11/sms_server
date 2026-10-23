# BiLSTM 문장 학습·벤치마크 실행 기록

2026-10-23 실행을 시작했다. **현재 진행 중이며 정식 학습·최종 테스트·벤치마크 결과가 완료된 보고서가 아니다.**

- 기존 코드 보존: `deb5df8`. 기존 모델 14개 hash 및 주요 baseline 2개 복사본 보존.
- 최신 데이터/공통 벤치마크 기준에 따라 새 50 gloss, 정면 F, BiLSTM-CTC scratch를 사용한다. 기존 318개 계획과 구분한다.
- 고정 표본: train 8,262 / val 1,181 / test 1,187. 다중 gloss: 7,637 / 1,091 / 1,099.
- 입력: 가변 길이 전체 문장 common2d float32 [T,465]. 출력: 순서 있는 gloss 배열.
- 예정 정식 설정: hidden 256, 2층 양방향, dropout .3, AdamW lr .0003/weight decay .0001, batch 16, 최대 60epoch/patience 10, seed 42/123/2026, CPU FP32.
- 선택 기준: multi-gloss val WER → 전체 val WER → 이른 epoch. 최종 test 전 설정 동결.
- 전체 AI 코드 테스트 79개 통과. 중단/재개 가중치 동등성도 통과. 실제 20문장 진단 overfit에서 WER 0, 배열 exact match 1을 확인했다. 이는 정식 validation/test 성능이 아니다.
- CPU oneDNN 방향별 prefix 처리의 logits·gradient와 기존 packed 경로의 일치를 확인했다. 문장 길이·모델 구조·양방향성은 유지한다.
- 벤치마크: 정렬 token macro F1/WER/S/D/I/exact match; batch1 FP32 model-only/recognition, 20 warmup/구간당100회/3 process; active parameter 및 실제 TorchScript 배포 package bytes.
- 세션 종료 이벤트/영상 추출을 포함한 E2E는 미측정으로 남긴다. 크기·F1의 임의 합격 한도를 만들지 않는다.

진행 상태: `/home/modeep/aaa/sms_server/ai/artifacts/sentence-benchmark-v1/protocol/status.json`

로그/결과 루트: `/home/modeep/aaa/sms_server/ai/artifacts/sentence-benchmark-v1/`

순차 실행기: `/home/modeep/aaa/sms_server/ai/scripts/run_sentence_bilstm_campaign.py`

실행기가 모든 단계를 완료하면 이 파일을 실제 3-seed 품질·지연·크기 결과로 갱신한다. 실패 시 status.json과 reports의 해당 단계 log를 확인하며 완료로 해석하지 않는다.

## 서버 재시작 후 재개

서버 재시작으로 원래 학습 프로세스가 중단되어 완료된 2epoch checkpoint부터 3epoch를 재개했다. 부분 진행한 3epoch는 다시 실행하며 원래 로그를 보존한다.

현재는 대화 서버와 독립적인 사용자 작업 `sms-bilstm-campaign-20261023.service`로 실행한다. 상태는 `systemctl --user status sms-bilstm-campaign-20261023.service`와 위 `protocol/status.json`에서 확인할 수 있다. 모델별 학습 완료 후 검증·크기·지연, 설정 동결, 최종 테스트와 결과 보고서 갱신을 순서대로 수행한다.

CPU에서 epoch당 약 140초가 관측됐다. 3개 seed의 최대 60epoch를 모두 채우면 학습만 약 7시간이며 조기 종료·부하에 따라 달라진다. 재시작으로 버린 부분 epoch와 재개 준비 시간은 완료 epoch의 시간 합계 외에 추가로 발생했다. `protocol/recovery-20261023.json`에 남겼다.
