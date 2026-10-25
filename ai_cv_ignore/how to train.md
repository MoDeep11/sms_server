# 2.63 TB 수어 영상 데이터 다운로드·학습 전략

작성 기준: 2026-09-27  
대상 데이터: AI Hub `수어 영상`(datasetKey는 다운로드 시점에 재조회)  
대상 코드: `ai/src/cv_pipeline`

## 브리핑 요약

**결론: 2.63 TB 전체 영상을 로컬이나 Colab Drive에 먼저 받지 않는다.** AI Hub의 파일 트리를 조회한 뒤 (1) 형태소/비수지 라벨, (2) OpenPose 키포인트, (3) 선정한 클래스의 정면 영상 순서로 선택 다운로드한다. 현재 모델은 영상 자체가 아니라 15프레임×529차원 특징을 학습하므로, 제공 키포인트를 올바르게 변환할 수 있다면 대부분의 MP4는 필요 없다.

첫 목표는 50개 단어의 기술 검증이다. 정면(F) 실촬영 키포인트와 형태소 라벨만으로 파이프라인을 끝까지 통과시킨 후 5시점과 원본 영상을 추가한다. 2.63 TB 전체 압축 해제를 시도하면 AI Hub 권고치인 원본의 2~3배, 즉 **최소 5.26~7.89 TB의 빈 공간**이 필요하므로 운영 여유를 포함해 8~10 TB급 작업 공간이 필요하다.

## 1. 근거가 되는 데이터 규격

첨부 가이드와 기술 보고서의 수치는 다음과 같다.

| 구분 | 항목 수 | 영상 수 | 촬영 조건 |
|---|---:|---:|---|
| 단어 실촬영 | 3,000 | 300,000 | 20명×5각도 |
| 문장 실촬영 | 2,000 | 200,000 | 20명×5각도 |
| 단어 가상 | 2,000 | 10,000 | 항목당 5각도 |
| 문장 가상 | 1,000 | 5,000 | 항목당 5각도 |
| 지숫자 | 200 | 4,200 | 21명×정면 |
| 지문자 | 800 | 16,800 | 21명×정면 |
| 합계 | 6,000 항목 | 536,000 클립 | 30 fps 키포인트 제공 |

원천 영상은 MP4, 가공 데이터는 형태소/비수지 JSON과 프레임별 키포인트 JSON이다. 키포인트는 OpenPose 계열의 `pose_keypoints_2d` 25점, 좌·우 손 각 21점, 얼굴 70점과 각 점의 `(x, y, confidence)`로 설명된다. 데이터 도메인은 범용 한국수어 전체가 아니라 **길찾기·교통·주소** 중심이다.

AI Hub 공개 페이지도 총 536,000클립, 형태소/비수지 JSON, 30 fps 키포인트 JSON을 명시하며 2023-12 라벨링 데이터 수정 이력을 표시한다. 따라서 오래된 사본 대신 최신 승인본을 받아야 한다. 참고: [AI Hub 수어 영상 데이터](https://www.aihub.or.kr/aihubdata/data/view.do?aihubDataSe=ty&dataSetSn=103)

## 2. 다운로드 전략

### 2.1 준비

1. AI Hub 로그인 후 데이터셋 상세 페이지에서 다운로드 사용 승인을 받는다.
2. 오픈 API 페이지에서 API key를 발급한다. 키는 저장소·노트북·로그에 쓰지 않고 셸 환경변수나 비밀 저장소로만 전달한다.
3. Linux 서버를 기본 다운로드 호스트로 쓴다. Windows라면 WSL2의 Linux 파일시스템에 받는다. 분할 압축 병합과 긴 경로, 대량 작은 파일 처리 때문이다.
4. 먼저 `aihubshell -mode l`에서 데이터명을 검색해 **현재 datasetKey**를 확인하고, `-mode l -datasetkey ...`로 파일명·용량·fileKey를 CSV나 로그로 보존한다. datasetKey나 fileKey를 문서에 고정값으로 박아 두지 않는다.

AI Hub 공식 도구는 승인 후 전체 또는 fileKey별 선택 다운로드를 지원한다. 또한 다운로드·병합·압축 해제를 위해 데이터 크기의 2~3배 공간을 권고한다. 참고: [AI Hub Shell 이용안내](https://www.aihub.or.kr/devsport/apishell/list.do)

```bash
# Linux/WSL 예시. 실제 키는 화면 출력·Git 기록에 남기지 않는다.
curl -o aihubshell https://api.aihub.or.kr/api/aihubshell.do
chmod +x aihubshell

./aihubshell -mode l | grep '수어 영상'
./aihubshell -mode l -datasetkey "$DATASET_KEY"

# 전체가 아니라 필요한 묶음의 fileKey를 선택한다.
./aihubshell -mode d \
  -datasetkey "$DATASET_KEY" \
  -filekey "$FILE_KEYS" \
  -aihubapikey "$AIHUB_API_KEY"
```

### 2.2 받는 순서

| 단계 | 다운로드 대상 | 목적 | 중단 조건 |
|---|---|---|---|
| D0 | 샘플·설명서·파일 트리 | 실제 JSON/폴더/파일명 확인 | 기대 스키마와 다르면 어댑터부터 수정 |
| D1 | 형태소/비수지 JSON 전체 또는 50단어 관련 묶음 | label, signer, angle, source manifest 작성 | 클래스·수어자 ID를 안정적으로 못 읽으면 중단 |
| D2 | 50단어의 키포인트 JSON, 우선 REAL/F | OpenPose→canonical 변환과 1차 학습 | 손/어깨 유효률 또는 label 정합성 기준 미달 시 중단 |
| D3 | 같은 50단어 REAL 5각도 | 시점 강건성 검증 | 정면 대비 성능 하락 원인 분석 |
| D4 | 같은 50단어 원본 MP4 일부 | MediaPipe와 제공 키포인트 A/B 비교 | MP4 재추출 이득이 없으면 영상 확대 다운로드 금지 |
| D5 | 목표 어휘 300개로 확대 | 제품형 isolated-sign 모델 | 성능·지연·unknown 거부 기준 통과 후 확장 |
| D6 | 문장/지문자 및 필요 영상 | CTC/Transformer 계열 후속 모델 | 현재 분류기에는 직접 투입하지 않음 |

압축 파일은 원본 보관 영역에 읽기 전용으로 두고, `raw/`, `staging/`, `derived/`, `runs/`를 분리한다. 체크섬과 파일 크기를 `download_inventory.csv`에 남긴다. 압축 해제 후 원본 ZIP을 즉시 지우지 말고, 무결성 검증과 백업 정책이 끝난 다음 처리한다.

## 3. 학습 데이터 제조

### 3.1 manifest를 먼저 만든다

최소 열은 다음과 같다.

```text
path,label,signer_id,split,source_type,sample_id,angle,capture_type,utterance_group
```

- `signer_id`: 제공자 단위 누수 방지.
- `utterance_group`: 같은 발화의 5개 각도 및 실사에서 파생된 가상 샘플을 같은 split에 묶기 위한 키.
- `capture_type`: REAL/SYN/CROWD를 분리해 성능을 별도 보고.
- `angle`: F/U/D/R/L별 일반화 성능 보고.
- `sample_id`: 중복 및 재처리 방지.

현재 `split_manifest.py`는 signer만 기준으로 나눈다. 실사-가상 파생 관계까지 보호하려면 group 기반 분할을 추가해야 한다. 데이터 제공 문서의 8:1:1은 출발점일 뿐이며, 수어자가 20명인 실촬영은 **14명 train / 3명 validation / 3명 test(70/15/15)**가 더 해석하기 쉽다. 마지막 test는 모델·임계값 결정에 사용하지 않는다.

### 3.2 OpenPose JSON을 우선 사용한다

제공 키포인트를 한 프레임씩 읽어 내부 canonical 형식으로 변환하고, 그 결과를 NPZ로 묶는다. 원본이 `(x,y,confidence)`이므로 confidence 임계값 이하를 `landmark_mask=0`으로 만들고 x/y는 영상 폭·높이로 정규화한다. OpenPose에는 실질적 z가 없으므로 z를 0으로 채운 뒤 `feature_version`을 MediaPipe 기반 버전과 구분해야 한다.

권장 버전 예:

```text
openpose74-v1: OpenPose 2D 좌표 + confidence mask
mediapipe74-v2: MediaPipe normalized xyz + presence/visibility mask
```

두 버전을 같은 모델에 무표시로 섞지 않는다. 혼합하려면 공통 2D 좌표계와 동일 landmark 의미로 투영한 뒤 source-domain feature 또는 domain augmentation을 둔다.

### 3.3 shard 크기와 예상량

현재 특징 하나는 대략 `15 × 529 × 4 byte = 31,740 byte`다. 부가 배열을 제외한 이론값은 50단어 실촬영 5,000클립 약 159 MB, 실촬영 단어·문장 500,000클립 약 15.9 GB다. 따라서 파생 shard는 원본 2.63 TB보다 훨씬 작다. 실제 크기는 NPZ 압축률과 메타데이터에 따라 달라지므로 2,048샘플 shard를 기준으로 측정 후 100~500 MB 정도가 되게 조절한다.

Drive에서 수십만 작은 JSON을 epoch마다 읽지 않는다. 전처리는 로컬 NVMe 또는 서버에서 한 번 수행하고, 학습은 shard만 GPU 호스트의 로컬 SSD에 stage한다.

## 4. 학습 실행 계획

### Gate A - 1클래스·10샘플 smoke test

- 실제 JSON 10개가 canonical로 변환되는지 확인.
- 영상/JSON 프레임 수, 손 좌우, 좌표 범위, NaN, confidence, 시간 순서를 시각 검수.
- 같은 샘플에서 AI Hub keypoint와 MediaPipe overlay를 비교.

### Gate B - 10클래스 overfit test

- 수백 샘플에 95% 이상 train accuracy가 가능한지 확인.
- 실패하면 데이터/label/좌표 문제로 보고 모델 확장을 금지.

### Gate C - 50단어 MVP

- 실촬영 50×20×5 = 5,000클립을 기본으로 사용.
- synthetic은 train에만 넣고 validation/test 성적은 REAL만 보고.
- 14/3/3 수어자 분리, 5개 각도 포함.
- checkpoint 선택 기준은 validation macro-F1. accuracy만으로 선택하지 않는다.
- test에는 top-1, macro-F1, 클래스별 recall, signer별/각도별 성능, expected calibration error, unknown false accept rate를 기록.

### Gate D - 실제 서비스 fine-tuning

- 팀 촬영 데이터는 사람·카메라·장소 단위로 분리.
- AI Hub pretrain → 팀 데이터 저학습률 fine-tuning.
- 웹캠 거리·조명·배경·손 가림·양손 교차·프레임 이탈·무동작을 별도 시험.
- confidence 0.60은 상수가 아니라 validation의 false accept/false reject 비용으로 결정.

## 5. 품질 기준과 자동 중단

- 손별 landmark 검출률, 양 어깨 검출률, 유효 프레임 비율을 sample 및 signer 단위로 저장.
- 제공 문서가 강조한 전체 이탈, 일부 이탈, 손 좌우 뒤바뀜, 손가락 순서 오류를 자동 플래그 후 표본 육안 검수.
- 유효 프레임 5개 미만, 잘못된 label, frame timestamp 역전, 중복 sample은 제외.
- 클래스별 train/val/test 존재 여부를 assert.
- 같은 signer 또는 `utterance_group`이 둘 이상의 split에 있으면 빌드를 실패시킨다.
- 실제 5각도는 독립 샘플 수 5배로 과장하지 않고, 같은 발화의 다중 시점으로 집계한다.

## 6. 인프라 권고

- **다운로드/전처리:** Linux, 8~10 TB HDD 보관 + 1~2 TB NVMe 작업 영역, 16코어 이상 CPU, 64 GB RAM 권장. 전체를 받지 않는 D0~D4 경로는 훨씬 작은 공간으로 가능하다.
- **50단어 학습:** 단일 12~24 GB GPU면 충분하다. 현재 BiLSTM은 계산량보다 데이터 전처리·입출력이 병목이다.
- **전체 어휘/연속수어:** 모델 구조 변경 후 24 GB 이상 GPU 또는 다중 GPU를 검토한다.
- **Colab:** 학습용으로만 사용. 2.63 TB 수신·압축 해제·수십만 JSON 전처리 호스트로 사용하지 않는다.

## 7. 실행 전 체크리스트

- [ ] AI Hub 승인 및 최신 파일 트리 확보
- [ ] 2023-12 수정 라벨 버전 확인
- [ ] JSON 샘플 100개 스키마·좌표·프레임 수 감사
- [ ] OpenPose→canonical 어댑터 및 overlay 검증
- [ ] `signer_id`와 `utterance_group`을 포함한 manifest 생성
- [ ] 10클래스 overfit gate 통과
- [ ] 50단어 signer-disjoint 학습 및 REAL-only test
- [ ] MediaPipe 추출과 AI Hub keypoint의 A/B 비교
- [ ] 데이터 이용약관·초상권·보관/폐기 정책 문서화

## 최종 판단

다운로드의 성공 기준은 2.63 TB를 모두 소유하는 것이 아니라, **검증 가능한 manifest와 재현 가능한 shard를 만드는 것**이다. 첫 학습에 필요한 실질 데이터는 50단어의 annotation/keypoint와 일부 원본 영상이며, 전체 MP4는 모델 성능상 필요하다는 A/B 근거가 생겼을 때만 단계적으로 확장한다.

