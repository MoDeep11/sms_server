# 보관 자료

현재 개발 기준은 저장소 루트의 `ai_cv.md`, `bench_mark_final.md`와 `sms-demo/README.md`다.

- `docs/`: 이전 CPU/GPU 보고서와 구현 과제. 당시 실험의 조건과 제안을 보존한다.
- `docs/pre-cv15/`: 15fps 통합 이전의 인수인계·최종 보고서 스냅샷. 최신 완료 상태로 해석하지 않는다.
- `tests/`: 개발·회귀 검사. 서비스나 노트북 실행에 필요하지 않다.
- `data_tools/`: 이전 MP4 선택·압축 해제 도구. 서비스 runtime과 분리한다.
- `archive-map.json`: 이번에 이동한 파일의 이전 경로와 원본 hash. 문서의 상대 링크는 이동한 위치에 맞게 조정했다.

회귀 검사는 루트에서 `PYTHONPATH=ai/src .venv/bin/python -m pytest -q cv_ai_ignore/tests ai_cv_ignore/ai/tests`로 실행한다. 기존 `ai_cv_ignore/`는 앞선 인수인계에서 보존한 backend·실험·검사 이력이며 그대로 유지한다. 데이터·가중치·학습 산출물은 경로/해시를 보존하기 위해 이동하지 않는다.
