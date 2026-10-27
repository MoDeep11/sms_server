# BiLSTM GPU 재학습 및 GPU 벤치마크

- 상태: `waiting_for_stgcn_and_tcn`, 단계: `dependency`, UTC: 2026-10-27T12:41:44.430681+00:00
- ST-GCN과 TCN 전체 작업 완료 후 GPU 1 TITAN Xp에서 순차 실행한다. ST-GCN/TCN 프로세스·코드·환경을 변경하지 않는다.
- CPU BiLSTM 3-seed 결과와 보고서를 보존했다. 새 출력 경로에서 seeds 42/123/2026을 scratch CUDA FP32로 학습한다.
- 모델·50개 ID map·manifest·feature·batch16·AdamW lr3e-4·weight_decay1e-4·최대60epoch·patience10·greedy 선택 정책을 유지한다.
- 캐시는 기존 검증된 128항목 제한 저장 정책을 사용한다. 원본 tensor·정답·순서·손실·최적화는 바꾸지 않는다.
- CUDA validation/test, 동일 GPU의 batch=1 지연 독립3회, 실제 FP32 TorchScript 크기와 CUDA export 품질을 별도로 기록한다.
- 기존 ST-GCN 실행기는 GPU 학습 후 CPU 지연을 측정한다. 이번 CUDA 지연과 그 CPU 지연을 같은 순위 표에 섞지 않는다.
- 과거 test 결과를 이미 본 뒤의 하드웨어 통일 재실험이며 새로운 독립 test로 주장하지 않는다. 기존 QA 입력 실패 1개는 빈 배열로 채점한다.
- 이유/상세: {"dependencies": [{"path": "/home/modeep/aaa/sms_server/ai/artifacts/sentence-stgcn-gpu-seed42-v1/protocol/status.json", "service": "sms-stgcn-gpu-seed42-20261027.service", "status": {"status": "completed_with_input_failure", "step": "summary", "updated_utc": "2026-10-27T12:35:02.791524+00:00", "report": "/home/modeep/aaa/sms_server/ai/reports/ST-GCN_GPU_seed42_20261027.md"}, "service_state": "inactive"}, {"path": "/home/modeep/aaa/sms_server/ai/artifacts/sentence-tcn-gpu-benchmark-v1/protocol/status.json", "service": "sms-tcn-gpu-campaign-20261027.service", "status": {"status": "running", "step": "train-42", "updated_utc": "2026-10-27T12:39:29.466654+00:00", "training_device": "cuda", "physical_gpu": "1"}, "service_state": "active"}], "reason": "user requested ST-GCN then TCN then BiLSTM; no overlapping GPU jobs"}
- 결과: `/home/modeep/aaa/sms_server/ai/artifacts/sentence-bilstm-gpu-benchmark-v1`
