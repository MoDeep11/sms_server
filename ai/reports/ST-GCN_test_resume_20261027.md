# ST-GCN 최종 테스트 원본 감사 및 재개

2026-10-27 17:16 KST 첫 test-42 단계가 `rejected source changed; audit it before evaluation`로 중단됐다. 이때 세 seed의 60epoch 학습, validation 평가, 모델 크기/export 및 CPU latency 독립 9process는 모두 완료되어 있었다.

기존 불량 입력 `NIA_SL_SEN0734_REAL17_F`의 source 경로가 없었다. REAL17 전체가 2026-10-25에 압축·검증 후 원래 경로에서 제거된 결과다. 입력 내용이 변조된 것으로 결론내리지 않고 보관본을 감사했다.

`REAL17.tar.zst` 전체 SHA-256이 기존 `REAL17.verified.json`과 일치하고, 해당 문장의 JSON 19개 모두가 동결된 `test-input-rejections.json`의 원래 해시와 일치함을 확인했다. 이 19개만 원래 경로로 복원하고 2026-10-27 17:20 KST 자동 평가 서비스를 재개했다. 압축 파일을 수정하거나 나머지 원본 전체를 풀지 않았다.

학습 코드·모델·feature·reference·test 모집단·decoder·동결 프로토콜·기존 빈 예측 채점 정책은 바꾸지 않았다. 완료 단계는 보존하고 최종 테스트부터 이어간다. 감사 근거는 `ai/config/stgcn-test-source-restoration-20261027.json`이며, 복원 전 별도 복사본은 실험 루트의 `preservation/rejected-source-restoration`에 있다.

이 문서는 중단 원인과 재개 근거다. 최종 테스트 및 전체 benchmark 완료 여부는 실험의 `protocol/status.json`과 `reports/summary.json`으로 확인한다.
