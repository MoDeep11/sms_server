# 수어 CV 학습 계획

## 결론

3TB 원본 영상을 Colab VM이나 Google Drive에서 매 epoch 읽지 않는다. 먼저 50개 타깃 gloss와 `unknown/background` 샘플만 메타데이터로 선별하고, 각 영상을 `[15, 529]` 특징 텐서로 변환하여 50~200MB NPZ shard로 저장한다. Colab GPU 학습은 이 shard만 사용한다.

MediaPipe는 이 프로젝트에서 재학습하는 모델이 아니다. 공개된 사전학습 Holistic 모델을 고정된 특징 추출기로 사용하고, 팀이 학습하는 대상은 `GlossLSTM`이다. MediaPipe 품질은 별도의 검출 성공률과 좌표 안정성으로 평가한다.

## 데이터 흐름

```text
AI Hub 3TB 원본
  -> 메타데이터에서 50 gloss만 선택
  -> AI Hub keypoint JSON을 canonical JSON으로 매핑
     또는 필요한 영상에만 MediaPipe 실행
  -> signer 단위 train/val/test 분리
  -> 74 points x xyz, 결측 mask, 속도, 거리 특징
  -> [15 frames, 529 features] NPZ shards
  -> AI Hub 사전학습
  -> 팀 촬영 데이터 fine-tuning
  -> ONNX export
  -> 웹 start/stop 세션에서 15-frame window, 5-frame hop 추론
```

## 74포인트 스키마

- 왼손 21 + 오른손 21
- 눈썹 8 + 입술 12
- 상체 pose 12(어깨부터 양손 엄지까지)
- 원본 좌표 222 + 속도 222 + 유효성 마스크 74 + 기하 특징 11 = 프레임당 529차원

스키마 변경 시 `FEATURE_VERSION`을 올려야 한다. 학습과 실시간 추론은 반드시 같은 버전의 전처리를 사용한다.

## 3TB 데이터 처리 전략

1. AI Hub 압축 파일 전체를 Drive에 풀지 않는다. 원본 보관 위치에서 annotation metadata만 먼저 읽어 타깃 gloss 파일 목록을 만든다.
2. keypoint JSON에 양손·얼굴·상체 좌표가 모두 있다면 영상을 디코딩하지 않는다. AI Hub 릴리스별 JSON 구조는 달라질 수 있으므로 실제 샘플을 확인한 뒤 `canonical_json.py` 입력 형태로 한 번 변환한다.
3. 얼굴 또는 손 좌표가 부족한 타깃 샘플만 원본 영상을 순차 디코딩해 MediaPipe를 실행한다. 전체 3TB에 MediaPipe를 돌리는 것은 피한다.
4. manifest를 1,000~5,000행 단위로 나눠 각 작업에 고유 `--job-id`를 준다. 첫 작업부터 동일한 50개 어휘 파일을 `--label-list target_glosses.txt`로 전달해 클래스 ID를 고정하고, 중단된 작업만 다시 실행한다.
5. shard는 Drive/GCS에 저장하되 학습 시작 시 현재 epoch에 필요한 몇 개를 Colab 로컬 SSD로 복사하는 방식이 가장 안정적이다. Drive에서 수십만 개 작은 JSON을 직접 읽지 않는다.

## 분리와 품질 기준

- 동일 signer는 한 split에만 존재해야 한다.
- 팀원 촬영도 사람 단위로 분리한다. 랜덤 영상 분리는 금지한다.
- 50개 클래스 각각 train/val/test에 존재하는지 검사한다.
- 유효 프레임이 5개 미만인 샘플은 제외한다.
- 손 검출률, 양 어깨 검출률, 클래스별 샘플 수를 전처리 리포트로 남긴다.
- 방향성이 있는 gloss는 좌우 반전을 적용하지 않는다.
- 무동작, 자세 전환, 프레임 밖 손을 `unknown/background` 데이터로 충분히 넣는다.

## 학습 순서

1. AI Hub 데이터로 50 gloss 분류 모델을 사전학습한다.
2. validation은 signer-disjoint top-1 accuracy와 macro-F1을 기준으로 선택한다.
3. 팀 촬영 데이터로 낮은 학습률(`1e-4` 이하)로 fine-tuning한다.
4. 카메라·조명·거리별 테스트와 실제 농인 signer 테스트를 별도로 수행한다.
5. confidence threshold 0.60은 고정 진리가 아니다. validation의 오인식/거부율 곡선으로 결정한다.

## 문장 시작/끝 제어 반영

버튼 또는 키보드가 `ControlledGlossSession.start()`와 `stop()`을 호출한다. 문장 경계는 해결되지만 문장 내부의 단어 경계는 자동으로 생기지 않는다. 현재 코드는 15프레임 윈도우를 5프레임씩 이동하고 연속 중복 gloss를 축약한다. 이 방식의 정확도가 부족하면 다음 단계에서 `blank` 클래스를 포함한 CTC 또는 별도 단어 경계 모델로 교체한다.

## 실행

저장소 루트에서:

```bash
python -m pip install -e "ai[dev]"

# 원본 manifest에 signer-disjoint split 부여
python -m cv_pipeline.split_manifest ai/data/manifest.csv ai/data/manifest.split.csv

# CPU 전처리. 여러 manifest chunk는 서로 다른 job-id 사용
python -m cv_pipeline.build_shards \
  --manifest ai/data/manifest.split.csv \
  --output-dir /content/drive/MyDrive/sign-shards \
  --job-id 00000 \
  --label-list ai/data/target_glosses.txt

# AI Hub 사전학습
python -m cv_pipeline.train \
  --data /content/drive/MyDrive/sign-shards \
  --output /content/drive/MyDrive/sign-runs/pretrain \
  --epochs 40 --batch-size 128

# 팀 촬영 데이터 fine-tuning
python -m cv_pipeline.train \
  --data /content/drive/MyDrive/team-shards \
  --output /content/drive/MyDrive/sign-runs/finetune \
  --init-checkpoint /content/drive/MyDrive/sign-runs/pretrain/best.pt \
  --epochs 15 --lr 0.0001

python -m cv_pipeline.export \
  /content/drive/MyDrive/sign-runs/finetune/best.pt \
  /content/drive/MyDrive/sign-runs/gloss-lstm.onnx
```

## 반드시 실제 데이터 확인 후 채울 부분

- AI Hub annotation의 정확한 JSON 키와 좌표 순서
- 50개 gloss 명칭과 AI Hub label ID 매핑
- 각 영상이 이미 단어 단위로 잘렸는지 여부
- 얼굴 랜드마크 제공 여부
- 방향성 gloss 목록
- 농인 signer가 포함된 독립 테스트 세트
