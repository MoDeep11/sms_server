# BiLSTM GPU 재학습·검증·최종 테스트·벤치마크 결과

- 완료 UTC: 2026-10-27T15:45:52.391733+00:00, 상태: `completed_with_input_failure`.
- 기존 CPU BiLSTM 결과와 체크포인트를 보존하고 seeds 42/123/2026을 scratch CUDA FP32로 재학습했다.
- 동일 데이터·모델·학습 예산·checkpoint 선택 규칙이다. 제한 캐시는 저장 방식만 변경한다.
- 학습·품질 평가·추론 지연은 GPU 1 TITAN Xp / Torch 2.9.1+cu126로 기록했다. Size/export 생성은 CPU tensor를 쓰며 활성 FP32 가중치는 동일하다.
- ST-GCN과 TCN 전체 작업 종료 후 순차 실행했다. CPU 지연과 CUDA 지연을 같은 열에서 비교하지 않는다.
- 주 성능은 다중 gloss test의 3-seed 평균±표본 표준편차다. 과거 test를 관측한 뒤 재실험이며 미관측 독립 test로 주장하지 않는다.

| Scope | Aligned Macro F1 | Corpus WER | Sequence exact match |
|---|---:|---:|---:|
| closed_all | 0.993076 ± 0.002568 | 0.007987 ± 0.002449 | 0.975849 ± 0.007360 |
| closed_multi | 0.993123 ± 0.003087 | 0.007475 ± 0.002625 | 0.976342 ± 0.008340 |
| closed_single | 0.981049 ± 0.006987 | 0.030303 ± 0.006561 | 0.969697 ± 0.006561 |

| Seed | Best/epochs | CUDA recognition p95 ms | Active params | Deployment MiB |
|---|---:|---:|---:|---:|
| 42 | 23/33 | 12.160 | 3,084,757 | 11.842 |
| 123 | 35/45 | 12.201 | 3,084,757 | 11.842 |
| 2026 | 33/43 | 12.218 | 3,084,757 | 11.841 |

- CUDA batch=1 / FP32 / 동시요청1. 길이별 warmup20·100회 측정 및 실제 val 분포를 독립3 process에서 기록했다.
- Recognition은 RAM feature 이후 전송+forward+decode다. Session E2E·원본 landmark 추출·네트워크는 미측정이다.
- 기존 불완전 test 원천 1개는 모델 추론 없이 빈 배열로 전체 test1187개에 포함했다. 제외·다른 각도 교체·QA 완화는 하지 않았다.
- 같은 실제 TorchScript를 CUDA에서 유효 val/test 전체에 적용해 eager gloss 배열과의 일치를 확인했다.
- 기존 CPU 결과: `/home/modeep/aaa/sms_server/ai/artifacts/sentence-benchmark-v1`. 새 GPU 결과: `/home/modeep/aaa/sms_server/ai/artifacts/sentence-bilstm-gpu-benchmark-v1`.
- 기본 배포 seed는 사전 지정한42다: `/home/modeep/aaa/sms_server/ai/artifacts/sentence-bilstm-gpu-benchmark-v1/exports/bilstm/seed-42/model-scripted.pt`.
- 새로운 signer·문장 조합·MediaPipe/의료 도메인 일반화와 ST-GCN GPU 지연의 공통 재측정은 별도 검증 대상이다.
