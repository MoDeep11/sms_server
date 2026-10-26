# ST-GCN 완료 점검 (2026-10-25 요청)

2026-10-26 GPU 전환: 점검 대상은 `sms-stgcn-gpu-transition-20261026.service`다. 기존 서비스는 08:39 KST 메모리 부족으로 종료됐고 seed42의 epoch22를 CPU에서 복구했다. seed42 완료·best/last 백업 이후, 두 TITAN Xp 호환성 검증을 통과하면 seed123/2026을 각각 GPU0/1에서 순차 학습한다. 기존 공통 계약은 보존하고 전환 계약은 `protocol/training-hardware-transition.json`에 기록한다. 평가와 최종 CPU latency 조건은 유지한다.

앱 예약 도구가 이 채팅에 제공되지 않아 서버 사용자 systemd timer로 10분마다 점검한다. 실행 중인 학습 코드·데이터·설정은 변경하지 않는다. 정상 진행은 로컬 checks.jsonl에만 기록하며 완료/실패/사용자 조치 필요 때만 데스크톱 알림을 요청한다. 데스크톱 알림 서버가 없으면 기록 파일이 근거다. 서버가 꺼져 있는 동안은 학습/점검이 실행되지 않는다. Persistent timer는 다음 사용자 세션에서 누락된 점검을 실행하지만 학습 서비스를 임의 재시작하지 않는다.

진행 상태: `ai/artifacts/stgcn-handover-watch/state.json`, 매 점검 기록: `checks.jsonl`. 수동 확인은 저장소 루트에서 `.venv/bin/python ai_cv_ignore/monitoring/stgcn_watch.py --status`. 타이머는 `systemctl --user status sms-stgcn-handover.timer`, 중지는 `systemctl --user disable --now sms-stgcn-handover.timer`다.

최상위 완료와 seed42/123/2026의 학습·val·size·9개 latency·freeze·test·export 동등성·summary 기록, checkpoint/export/panel hash, test 모집단과 입력 실패 정책을 확인한다. 학습 서비스가 종료된 뒤에만 후속 검증을 실행해 latency 측정과 겹치지 않는다. 문서/데모 원본을 다른 작업에서 수정하면 자동 덮어쓰기를 거부하고 조치를 요청한다.

완료 후 정해 둔 validation WER 근접/CPU지연/크기 규칙으로 기본 모델을 선택하고 bench_mark.md·ai_cv.md·최종 근거 JSON을 생성한다. 기존 문서 스냅샷·초기 벤치마크/재개 스냅샷·모델별 최종 보고서는 ai_cv_ignore로 보존한다. 실행/재개에 실제로 읽히는 CV 코드와 보존계약, 가중치/데이터는 유지한다. 노트북 패키지의 진단 가중치는 정식 ST-GCN seed42로 갱신하고 세 실행기의 sample을 확인한다. 그 뒤 회귀 테스트, 사용자 kimwonshin의 작성자 정보로 새 커밋, feat/cv-ai에 일반 push, 원격 hash 확인을 수행한다.

최종 push 성공 후 timer를 자동 비활성화한다. 원격 충돌·인증 만료·다른 파일의 staging 등이 있으면 강제 push나 기존 커밋 재작성 없이 중단하고 다음 점검에서 재확인한다. 기존 공개된 Codex 작성자 커밋의 이력은 재작성하지 않으며 이번 설정과 후속 결과 커밋은 사용자 계정으로 작성한다. GitHub 인증은 저장소 밖 사용자 전용 디렉터리에 있고 토큰을 파일/로그/커밋에 복사하지 않는다.

이 도구와 관련 테스트는 프로젝트 실행에 필요하지 않은 모니터링/정리 코드이므로 처음부터 ai_cv_ignore 아래에 둔다. 최종 문서 생성은 관측된 수치를 템플릿에 반영하는 로컬 프로그램이며, 채팅 에이전트를 예약 실행하거나 추가 유료 API를 호출하지 않는다.
