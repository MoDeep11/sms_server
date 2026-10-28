# CV 구현 고려사항

갱신: 2026-10-28. 현재 구현은 [ai_cv.md](ai_cv.md), 내부 API 연결은 [contracts/README.md](contracts/README.md)를 따른다. 과거 `implement_problem.md`는 [보관 문서](cv_ai_ignore/docs/implement_problem.md)이며 이 파일과 구분한다.

## Confidence의 MediaPipe 환경 검증

**담당: 사용자(CV 담당자). 성격: 후속 검증을 위한 단순 고려사항. 현재 confidence 반환·API 연동·개발 진행의 필수 선행조건이나 차단 사유로 두지 않는다.** 사용자 요청에 따라 기존 OpenPose 보정기로 계산한 confidence를 MediaPipe 입력에도 반환한다. backend 담당자에게 보정기 재학습이나 CV 검증 업무를 넘기는 항목이 아니다.

### 현재 사실

- 문장/토큰 confidence 보정기는 OpenPose 15fps 관측과 30fps 모델 시간축 복원 경로에서 학습·평가했다.
- MediaPipe 입력에서 같은 보정기로 산출한 값이 실제 정답률과 일치하는지는 아직 정량 검증하지 않았다.
- 실제 영상의 서비스 실행 검사는 입력·추론·결과 반환을 확인한 것이다. confidence의 확률 정확도 검증과 구분한다.
- 질문 분류기 점수도 MediaPipe에서는 전이한 추정값이며 `is_question` 및 해당 상태와 함께 해석한다.

### 현재 반환 정책

| 항목 | 구현 |
|---|---|
| `confidence` / `sentence_confidence` | 기존 문장 보정기가 계산한 수치 반환. 전체 gloss 배열 완전 일치에 대한 추정값 |
| `token_confidences[].confidence` | 기존 토큰 보정기가 계산한 수치 반환 |
| `calibration_status` | runtime `transferred_openpose15_unvalidated`, protobuf `TRANSFERRED_OPENPOSE15_UNVALIDATED` |
| `input_source` / `domain_status` | 실제 출처 `mediapipe` / `mediapipe_not_validated` 유지 |
| `question_confidence` | 얼굴 정보가 유효하고 질문 분석이 켜져 있으면 기존 질문 점수 반환. `EXPERIMENTAL_DOMAIN_TRANSFER` 표시 |
| 중간 결과 | confidence 추정값 반환, `PARTIAL_NOT_CALIBRATED` 및 `is_final=false` 표시 |
| 미검증 여부 | 정보 표시. 이 사실만으로 `UNCALIBRATED_DOMAIN` FALLBACK을 강제하지 않음 |
| 기존 QA/저신뢰 | 입력 품질 실패·빈 gloss·confidence 0.99 미만의 처리 유지. FALLBACK에서도 계산된 confidence를 diagnostic_result/observed_confidence로 제공 |

입력 자체가 거절됐거나 보정기를 적용할 수 없는 경우는 optional 미설정을 유지한다. 질문 비활성/얼굴 관측 부족을 false 또는 0으로 채우지 않는다. 출처를 OpenPose로 바꾸거나 raw_score를 confidence에 복사하지 않는다. 현재 정책 변경은 검증 완료나 성능 향상을 의미하지 않으며 기존 benchmark 수치를 변경하지 않는다.

### 이후 검토할 방법 — CV 담당자가 필요에 따라 진행

정답이 있는 영상으로 MediaPipe 특징을 만들고 보정용/개발/Test를 분리해 Brier·ECE·수락 비율·수락 문장 정확도를 평가할 수 있다. 이후 실제 웹캠의 조명·거리·가림·촬영 속도 차이를 확인한다. 기존 TCN 인식 성능이 충분하다면 보정기만 재학습할 수 있다. 현재 작업에서 이 평가나 전체 모델 재학습을 수행한 것은 아니다.
