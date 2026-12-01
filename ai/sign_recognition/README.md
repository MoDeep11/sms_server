# SMS RTMW native15 수어 인식

현재 서비스 선택은 **RTMW-x 384×288 + R5 TCN 97라벨 seed42**입니다. 실제 문장과 응급 단어를 동일한 lexical CTC로 출력합니다. 모델 ID는 `rtmw-data-r5-tcn-u97-seed42`입니다.

- 구조·입력·학습 과정·선정 근거: [Softwave architecture](../../docs/softwave/architecture.md)
- 수치·비교·검증 범위·운영 점검: [Softwave benchmark](../../docs/softwave/benchmark.md)
- 가중치: [R5 RTMW CV bundle](https://github.com/MoDeep11/sms_server/releases/tag/cv-rtmw-r5-20261201)

## 설치 및 실행

저장소 루트에서 CV 전용 Python3.10~3.12 환경을 사용합니다. LLM/STT/TTS 환경과 분리합니다.

```bash
python -m pip install -r ai/requirements-cv.txt
python -m pip install --no-deps -r ai/requirements-cv-rtmw.txt
export PYTHONPATH="$PWD/ai/src:$PWD/ai"
python ai/scripts/download_rtmw_models.py --download
python -m cv_pipeline.cv_service --bind 127.0.0.1:50052 \
  --device cuda --extractor rtmw --rtmw-provider cuda --threads 2
```

비공개 Release에는 `GITHUB_TOKEN` 또는 `GH_TOKEN`이 필요합니다. 이미 자산이 있다면 네트워크 없이 다음을 실행합니다.

```bash
python ai/scripts/download_rtmw_models.py \
  --local-model-dir /path/to/extraction/models \
  --local-checkpoint /path/to/rtmw-data-r5-tcn-u97-seed42/best.pt
```

모든 자산이 준비된 후 같은 스크립트를 인자 없이 실행하면 SHA만 검증합니다. 모델·프로필·어휘는 `ai/config/cv-deployment.json`에 고정되어 있습니다. 모델 파일과 RTMW/YOLOX-M ONNX는 일반 Git에 넣지 않습니다. 기동 중 다운로드하지 않습니다.

RTMLib를 일반 설치하면 CPU `onnxruntime` 패키지가 GPU Runtime을 덮어쓸 수 있으므로 반드시 위 `--no-deps` 설치를 사용합니다. CUDA provider 비활성화는 기동 오류로 드러납니다. Docker 이미지 빌드 검증 상태와 로컬 검증 환경 차이는 부스 벤치마크 문서를 확인합니다.

## 입력 계약

입력은 native15, canonical74, 전체 발화입니다. `xy`는 픽셀 좌표 `[T,74,2]`, `landmark_mask`는 이진 `[T,74]`, `detector_score`는 원래의 RTMW 점수 `[T,74]`입니다. RTMW 출력133점에서 왼손21·오른손21·얼굴20·몸12로 매핑합니다.

특징 입력은 float32 `[T,465]`입니다. 반드시 같은 프레임 인덱스로 `quality[T] = mean(clip(detector_score,0,1)*landmark_mask)`도 전달합니다. RTMW 경로는 quality가 없으면 거부하며 마스크 평균으로 대체하지 않습니다. `frame_mask` 패딩이 있는 파일은 유효 prefix만 사용합니다.

```bash
python -m sign_recognition.inference --landmarks /path/to/features-with-quality.npz \
  --input-source rtmw --device cuda
```

```python
from sign_recognition.inference import NativeSession
session = NativeSession('ai/sign_recognition/checkpoints/best.pt',
    profile='ai/sign_recognition/inference_profile.json',
    input_source='rtmw', device='cuda')
result = session.predict_features(features, quality=quality)
print(result['glosses'])
```

NPZ에는 `features`와 `quality`, 또는 `xy`·`landmark_mask`·`detector_score`·15fps `timestamp_sec`를 저장합니다. 입력 한 프레임은 모델 한 프레임이며30fps 복원은 하지 않습니다.

## 출력과 지원 범위

97개 Gloss ID1~97과 blank0, 총98개 CTC logit을 사용합니다. 문장과 고립 단어에 별도 분류 헤드를 사용하지 않습니다. 응급 E49는 포함하지만 신체 ‘다리’는 유효 학습 영상이 없어 미지원입니다. 교량 WORD1599로 대체하지 않았습니다.

`confidence`는 해당 체크포인트·RTMW REAL06 자체 보정이며, 다른 추출기의 프로필을 허용하지 않습니다. `is_question`은 얼굴 관측·질문 기능·보정 상태에 따라 null일 수 있습니다. 토큰 emission 구간은 정답 단어 구간 경계와 다릅니다. UNKNOWN은 약한 프레임 보조 감독이고, CTC blank나97번째 어휘 밖 단어가 아닙니다. 현재 추론은 UNKNOWN 보조 출력을 별도 필터로 사용하지 않습니다.

## 검증과 기존 기록

```bash
python ai/scripts/smoke_cv_service.py --extractor rtmw --device cuda \
  --video /path/to/clip.mp4 --output /tmp/rtmw-smoke.json
```

이 검사는 실제 RTMW factory와 gRPC START·JPEG·preview·FLUSH·질문off를 사용합니다. 새 촬영 정확도나 전체 백엔드·LLM·TTS 성능 검증과 구분합니다. proto와 외부 메시지 형식은 변경하지 않았습니다.

선택한 R5의 고정 REAL17 RTMW 문장 완전일치98.84%, WER0.352%, 응급 단어 완전일치91.11%입니다. 모델 p95 약2.07ms는 준비된 특징부터 decode까지이며 전체 번역 응답 시간이 아닙니다.

`results/rtmw-benchmark.csv`, `rtmw-metrics.json`, `rtmw-config.json`, `rtmw-verification.json`이 이번 근거입니다. `results/benchmark.csv`와 `legacy-native15-*`는 이전 S50 문장CTC+별도 응급 단어 헤드 모델의 과거 기록입니다. 기존 `training/config.yaml` 및 학습 CLI는 그 이전 휴대용 실험 설정이며 이번 R5 전체 데이터 혼합을 재현하는 명령으로 간주하지 않습니다. 새 R5의 실제 설정은 `results/rtmw-config.json`과 부스 문서에 기록했습니다.

이전 이미지로 복구할 때는 이전 checkpoint·profile·vocabulary·배포 설정을 모두 함께 복구합니다.
