# CV15 최종 실험 runtime 스냅샷

`cv_result.py`는 MediaPipe confidence 반환 정책 변경 전 원본이다. `ai/artifacts/cv15-final-v2/runtime-freeze.json`의 원래 hash와 일치한다. 당시 benchmark와 confidence 미제공 영상 검사 기록을 재현·감사할 때 사용한다.

현재 실행 코드는 `ai/src/cv_pipeline/cv_result.py`다. MediaPipe에도 기존 보정기의 추정 confidence를 반환하고 전이/미검증 상태를 표시한다. 이 스냅샷으로 runtime을 교체하지 않는다. OpenPose 경로 출력이 기존과 동일한지는 현재 회귀 검사에서 원본과 직접 비교한다.
