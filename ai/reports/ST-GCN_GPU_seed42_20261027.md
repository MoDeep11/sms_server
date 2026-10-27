# ST-GCN seed42 GPU 재학습

- 상태: `running`, 단계: `train-42`, UTC: 2026-10-27T09:55:23.852278+00:00
- 저장된 epoch: 0 / 최대60, patience10.
- GPU0 TITAN Xp, PyTorch2.9.1+cu126, FP32, seed42 scratch. CPU 가중치를 초기값으로 쓰지 않는다.
- 동일 feature/label/split, batch16, lr3e-4, weight_decay1e-4, dropout0.3 및 기존 checkpoint 선택 정책.
- 기존 CPU42 및 GPU123/2026의 완료 결과와 문서·데모 기본 모델은 보존한다.
- 완료 후 CPU val/size/export/독립3회 latency/freeze/test/export 동등성 확인, GPU 3seed 별도 집계.
- 기존 test 결과를 이미 관측한 뒤의 장치 통일 재실험이다. Test로 hyperparameter나 checkpoint를 선택하지 않는다.
- 로그: `/home/modeep/aaa/sms_server/ai/artifacts/sentence-stgcn-gpu-seed42-v1/reports`
- 오류: 없음
