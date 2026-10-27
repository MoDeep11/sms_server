# ST-GCN seed42 GPU 재학습 및 GPU 3seed 비교

- 완료 UTC: 2026-10-27T12:35:02.791317+00:00. 기존 결과는 모두 hash 일치, 변경 없음.
- seed42 GPU0 scratch, 나머지 두 GPU seed의 기존 결과를 그대로 재사용했다. CPU42를 이어 학습하지 않았다.
- 장치 통일 재실험이며 기존 test 관측 이력이 있다. 데이터·학습 조건·검증 선택 기준은 유지했다.
- GPU 3seed test multi F1: 0.873183 ± 0.036161.
- GPU 3seed test multi WER: 0.099522 ± 0.022312.

| 학습 | Best/실행 epoch | Test multi F1 | Test multi WER | CPU recognition p95 ms |
|---|---:|---:|---:|---:|
| 기존 CPU42 | 54/60 | 0.852933 | 0.115254 | 61.708 |
| GPU42 | 60/60 | 0.914100 | 0.075880 | 62.063 |
| GPU123 | 56/60 | 0.845517 | 0.120209 | 61.821 |
| GPU2026 | 51/60 | 0.859931 | 0.102477 | 62.204 |

추론 latency는 동일 CPU·FP32·batch1·4threads·독립3process다. 학습 속도와 구분한다.
기존 불량 test 입력 1개는 원래 빈 예측 정책으로 포함했다. Test 전체 1,187개, multi 1,099개.
이 결과는 별도 보고서이며 기존 benchmark/기본 배포 모델을 자동 변경하지 않는다.
원본 결과: `/home/modeep/aaa/sms_server/ai/artifacts/sentence-stgcn-gpu-seed42-v1/reports/summary.json`
