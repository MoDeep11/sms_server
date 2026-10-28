# CV 인수인계 — ST-GCN 정식 결과 반영

최신 마감 범위는 OpenPose15fps·별도 학습형 질문 판별기 우선이다. 사용자 확인에 따라 의문형 표시=문장 전체 질문, 무표시=비질문으로 확정했고 [질문 라벨 계약](../../../ai/config/question-label-contract-20261028.json)과 문장별 정답 파일을 준비했다.15fps 특징 생성·질문 모델 학습·confidence 보정은 아직 실행하지 않았다. MediaPipe 재추출·수동 표정 규칙은 후속 과제다.

2026-10-28 추가 검토: 동일 GPU 추론 비교, 15fps 웹/MediaPipe 적용 한계와 재학습·모델 병용 판단은 [bench_mark_final.md](../../../bench_mark_final.md)를 먼저 확인한다. 사용자 제시3초 응답 목표에서는 BiLSTM을 웹 품질 우선 후보로 검증하며, 기존 개발 기본값 TCN과 비교한다. 아래 수치·가중치는 기존 CPU 비교 및 데모의 이력이다.

갱신 시각: **2026-10-27T17:30:00+09:00**. BiLSTM·TCN·ST-GCN의 정식3seed 학습, validation, export/크기, 독립3process latency, protocol 동결, test, export 품질 대조가 완료됐다. 다음 개발의 기본 모델은 **TCN seed42**다. 수치·선택 규칙·한계는 [bench_mark.md](../bench_mark_cpu.md), 기계 판독 근거는 [최종 스냅샷](../../../ai/config/benchmark-evidence-final.json)을 확인한다.

## 진행 내용과 이력

CV 역할에서는 AI Hub/MediaPipe canonical74 변환, common2d 전처리, signer 분할, 단어 분류, 의미 정정49-label baseline, 자연 문장 CTC, 문장 어휘 조사/50-gloss 데이터 준비, 세 모델의 학습·검증·벤치마크·export·노트북 데모를 구현했다. 신유원 개인의 작업별 담당 귀속은 노션 접근이 해결돼야 대조할 수 있다. 이전 조사에서 [지정 노션](https://app.notion.com/p/39b7bd56bab180f1bbd5f48a55e8cee7?source=copy_link)은 접근 불가였고, 이 문서는 저장소·실제 산출물 근거다.

정정49-label BiLSTM의 val/test macro-F1은0.977411/0.980650이지만 단어 분류 결과다. 318-gloss 조사는 어휘 coverage이며 현재50-gloss 문장 WER가 아니다. 초기529차원·15프레임 계획과 현재465차원 전체 문장 계약도 구분한다. 자세한 기존 인수인계는 [완료 전 문서](../../../ai_cv_ignore/handover/ai_cv-before-stgcn-final.md), 설계는 [BiLSTM](../../../ai_cv_ignore/BiLSTM!!!.md)·[TCN](../../../ai_cv_ignore/TCN!!!.md)·[ST-GCN](../../../ai_cv_ignore/ST-GCN!!!.md)에 보존했다.

ST-GCN v1은 train20 overfit gate 미달로 종료됐다. v2는 동일 표본·feature·reference·greedy에서 진단만 dropout/weight decay를 제거해 추가1epoch WER0으로 원래 gate를 통과했다. 정식3seed는 진단 가중치를 사용하지 않고 원래 dropout0.3/weight_decay1e-4 조건의 scratch 학습이다. v1 실패·복구 기록과 모델을 보존했고 v2 최종 보고서는 [보관 폴더](../../../ai_cv_ignore/ai/reports/ST-GCN_training_benchmark_v2.md)에 있다.

## 입력·출력 계약

```text
OpenPose JSON 또는 MediaPipe 영상/카메라
→ canonical74 xy[T,74,2] + landmark_mask[T,74]
→ float32 features[T,465] (문장 전체 T 유지)
→ BiLSTM / TCN / ST-GCN + CTC
→ {"sample_id":"...", "predicted_glosses":["여기","명동","지하철"]}
```

왼손21+오른손21+얼굴20+몸12다. `canonical74-common2d-v1`/`common2d74-v1`, blank0/gloss1~50이며 `ai/config/sentence-new-friendly50-v1-labels.txt`의 순서를 유지한다. 어깨 중심/크기 정규화·짧은 결측 보간을 사용한다. Prefix time mask와 관절 관측 mask는 별개다. 모델 입력은 반전하지 않고 카메라 미리보기만 반전한다. `SentenceSession`은 start/append/finish로 사용하며 전체 문장이 끝난 뒤 순서·반복을 보존한 gloss 배열을 반환한다. 한국어 자유 문장 생성이나 자동 문장 경계·실시간 확정 출력은 포함하지 않는다.

## 데이터·가중치·재현

공통 F source-backed closed train/val/test=8,262/1,181/1,187문장, multi=7,637/1,091/1,099문장이다. Train은 REAL01~16 중06/08 제외, val06/08, test17/18이다. Seeds42/123/2026, 기본seed42 정책을 유지한다. Best는 multi val WER→전체 val WER→이른epoch로 정한다.

- 공통 manifest/NPZ/receipt: `ai/artifacts/sentence-benchmark-v1/data/`.
- 결과 루트: `sentence-benchmark-v1`, `sentence-tcn-benchmark-v1`, `sentence-stgcn-benchmark-v2` (모두 `ai/artifacts/` 아래).
- 기본 checkpoint: `ai/artifacts/sentence-tcn-benchmark-v1/runs/tcn/seed-42/best.pt`.
- 기본 TorchScript: `ai/artifacts/sentence-tcn-benchmark-v1/exports/tcn/seed-42/model-scripted.pt`.
- `runs`, `protocol`, `predictions`, `latency`, `exports`, `reports`를 함께 보존한다. 절대 경로·receipt·동결 hash를 깨지 않도록 모델/데이터는 이동하지 않았다.
- `.pt`·`.onnx`·원천 데이터·artifacts는 Git 제외 대상이다. GitHub clone만으로 모델/데이터가 복구되지 않는다. 서버 자료 또는 준비된 `aaa/sms-demo`를 별도로 전달한다.

## 개발에 필요한 코드와 실행

`ai/src/cv_pipeline/`에 canonical mapping·전처리·문장manifest/features·세 모델/CTC·runtime/session·train/evaluate/export·freeze/benchmark/report를 유지한다. `ai/scripts/run_sentence_*_campaign.py`는 단계별 완료 기록과 epoch 재개를 지원한다. 현재 학습/평가와 재현에 읽히는 graph/vocabulary/preservation 계약은 남겼다. 감사 기록만을 위해 만든 과거 스냅샷·보고서·테스트·백엔드 등은 `ai_cv_ignore/`에 있다.

```bash
# 서버 저장소: 개발 설치와 보관된 회귀 테스트
python -m pip install -e 'ai[dev]'
python -m pytest ai_cv_ignore/ai/tests -q
# 새 위치에 모델/runtime/sample을 묶어 복사
python sms-demo/prepare_demo.py --output /path/to/new-sms-demo
# 준비된 데모 폴더에서 설치 후 정식 모델 실행
python test_stgcn.py --sample
python test_tcn.py --camera 0
```

[데모 안내](../../../sms-demo/README.md)에 가상환경·카메라 설치·Space 시작/종료·동영상/NPZ·장치 옵션이 있다. 서버의 headless OpenCV와 노트북 GUI OpenCV는 별도 환경을 사용한다. Source `sms-demo/`는 Git에 보존하고 형제 폴더 `aaa/sms-demo/`에는 정식 모델 포함 전달본을 둔다.

## 완료 확인과 후속 작업

완료 판정은 최상위 status만으로 하지 않았다. Seeds42/123/2026의 학습·val·size·9개 latency·freeze·test·export 동등성·summary 단계 완료, 동일checkpoint hash·panel·test1,187 reference·QA실패1개 정책을 확인했다. 완료 후 회귀 테스트와 독립 데모 예제를 확인한 기록은 `ai/artifacts/stgcn-handover-watch/`에 있다. 실제 노트북 카메라 일반화 시험을 새로 수행했다는 뜻은 아니다.

공통 test QA불량1개는 추론 없이 빈 예측으로 채점하므로 상태는 `completed_with_input_failure`다. 신규 signer/자연 문장·비수어/OOV·희소/critical gloss·MediaPipe와 OpenPose의 paired 비교·의료/응급 domain·문장 종료 후 E2E를 추가 검증한다. Test2명과 과거 평가 이력이 있어 독립 신규 사용자 일반화를 단정하지 않는다. Recognition 지연으로 서비스1초 목표 달성을 주장하지 않는다.

`ai_cv_ignore/`는 Git에 포함하는 보관 폴더다. 과거 문서·백엔드·초기 앱/컨테이너/계약·notebook·회귀 테스트·진단/모니터 도구를 보관했다. 과거 문서의 절대경로는 당시 기록이다. 라이브 학습/재개 코드와 데이터 위치는 유지했다. 10분점검 타이머는 최종커밋 push 성공 후 자동 종료하며, 실패 시 모델을 임의 재학습하거나 기준을 완화하지 않는다.
