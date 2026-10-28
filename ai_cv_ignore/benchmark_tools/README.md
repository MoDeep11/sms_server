# 2026-10-28 GPU 비교 보조 도구

서비스 실행이나 학습에 필수적이지 않은 실험 실행기를 이 폴더에 보관한다.
최종 판단은 저장소 루트의 `bench_mark_final.md`를 따른다.

- `run_gpu_latency_final.py`: 기존 ST-GCN CUDA 학습 seed42/123/2026을 같은 물리 GPU1에서 각각 독립3 process로 측정하고, TCN/BiLSTM seed42도 같은 조건으로 다시 측정한다. 추가 학습·checkpoint 선택을 하지 않는다. 기존 공통 측정 모듈을 그대로 호출하며, ST-GCN CPU/CUDA eager/CUDA export의 전체 유효 val/test gloss 배열 일치도 확인한다.
- `audit_benchmark_domain.py`: 기존 manifest/feature receipt에서 수행자·원천·fps·문장 구성 중복을 감사한다. 기존 데이터와 split을 수정하지 않는다.
- `measure_gpu_recognition_isolated.py`: 위 기존 프로토콜의 같은 입력 model-only→recognition 순서가 주는 준비 상태의 영향을 피하도록, 세 모델 seed42를 각각 독립3 process에서 recognition만 측정한다. 기존 비교를 완료한 다음 실행하고 그 근거 JSON에 별도 프로토콜로 추가한다. 최종 보고서의 대표 지연은 이 단독 측정값이다.
- `prepare_question_labels.py`: 사용자 확인 정책에 따라 원본 의문형 속성을 문장 전체 true/false로 보존한다. 원본 주석 hash와 수행자 분할을 검증하고 별도 labels JSONL과 추적 가능한 계약 JSON을 만든다. 과거 manifest를 변경하거나 분류기를 학습하지 않는다. 같은 출력이 있으면 덮어쓰지 않는다.

루트에서 `ai/.venv-gpu/bin/python`으로 실행한다. GPU 실행기는 기존 버전 출력 디렉터리가 있으면 중단하므로, 반복 실험은 코드의 OUTPUT과 근거 파일명을 새 버전으로 변경해 분리해야 한다. 다른 compute 작업이 GPU1에서 실행 중이면 중단한다.

원시 측정은 Git에서 제외되는 `ai/artifacts/sentence-gpu-latency-final-20261028/`에,
공유할 요약 근거는 `ai/config/benchmark-evidence-gpu-final-20261028.json`과
`ai/config/benchmark-domain-audit-20261028.json`에 저장한다. 실행에는 기존 데이터와 모델 산출물이 필요하다.
