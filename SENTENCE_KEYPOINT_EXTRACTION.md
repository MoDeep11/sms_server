# 두 라벨 목록을 합친 문장 keypoint 선택 추출

이 문서는 정면 F 기준이다. 1~18번의 D/F/L/R/U 5방향 처리와 공간 제한은
[5방향 처리 가이드](/home/modeep/aaa/sms_server/SENTENCE_KEYPOINT_ALL_ANGLES.md)를 따른다.

대상은 REAL/SEN 문장이며 정면 F만 보관한다. 다운로드와 추출은 ZIP 하나씩 진행한다.
스크립트는 ZIP을 삭제하지 않는다. 이 가이드는 기존 라벨 파일과 다른 학습 코드를 변경하지 않는다.

## 선별 규칙

- `/home/modeep/aaa/sms-data/manifests/new friendly labels.txt`와
  `/home/modeep/aaa/sms-data/manifests/word-first-MVP.txt`의 합집합을 사용한다.
- `다리`는 항상 제외한다. 현재 두 목록 기준 허용 라벨은 97개다.
- 문장 전체의 모든 gloss가 허용 목록 안에 있어야 한다. 허용 라벨이 하나만 들어 있는
  문장을 고르는 방식이 아니며, 문장 안의 OOV token만 지우지도 않는다.
- `눈`, `팔`, `찔리다`가 포함된 문장은 의미 검수 전까지 보류한다.
  REAL/SEN 주석에는 WORD ID가 없으므로 WORD0005/1599/2553/2639 제외 규칙만으로
  내리는 눈, 숫자 8, 양심에 찔리다를 구분할 수 없다.
- 문장별 의미 확인 후 `--reviewed-samples` 목록에 넣은 표본만 위 세 동음이의어를 허용한다.
  목록은 `NIA_SL_SEN0001_REAL01_F`처럼 canonical sample ID를 한 줄에 하나씩 쓰는 형식이다.
  예시 ID가 검수됐다는 뜻은 아니다. 승인 목록은 해당 문장 안의 모든 동음이의어를 확인했다는 뜻이다.
  `다리`는 이 옵션으로도 허용되지 않는다.
- 빈 정답, 잘못된 시간 구간, 누락 keypoint, 프레임 번호가 0부터 연속되지 않는 문장은
  제외 사유를 보고서에 기록한다. 누락 frame을 자동 생성하거나 시간축을 압축하지 않는다.
- 남은 공간에서 추출 예상 용량을 빼도 10GB 이상 남을 때만 추출한다.
  다운로드·병합 중 필요한 임시 공간까지 보장하는 기준은 아니다.

## 첫 ZIP 확인

아래 명령은 같은 Bash 터미널에서 순서대로 실행한다. 추가 라이브러리 설치 없이 Python 3.10 이상으로 실행된다.

```bash
sentence_zip='/home/modeep/aaa/sms-data/staging/sentence-keypoints/train-01/004.수어영상/1.Training/라벨링데이터/REAL/SEN/01_real_sen_keypoint.zip'
sentence_selector='/home/modeep/aaa/sms_server/ai/src/cv_pipeline/select_sentence_keypoints.py'

sentence_select_args=(
  --zip "$sentence_zip"
  --metadata-root /home/modeep/aaa/sms-data/raw/sentence/metadata
  --labels
    '/home/modeep/aaa/sms-data/manifests/new friendly labels.txt'
    '/home/modeep/aaa/sms-data/manifests/word-first-MVP.txt'
  --output-root /home/modeep/aaa/sms-data/raw/sentence/keypoints-selected
)

python3 "$sentence_selector" "${sentence_select_args[@]}" \
  --report "${sentence_zip}.select-dry.json"
```

이 명령은 ZIP의 목록만 읽는다. 실제 JSON 파일은 압축 해제하지 않는다.
`ready: true`, `space_ok: true`, `selected_clips`, `selected_allocated_bytes`를 확인한다.
`missing_clips`와 `incomplete_clips`는 추출에서 제외된 문장 목록이다. 전체 제외 사유는 보고서의 `rejected`에 있다.

## 실제 선택 추출

```bash
python3 "$sentence_selector" "${sentence_select_args[@]}" \
  --report "${sentence_zip}.select-extract.json" \
  --extract
```

출력 예시 구조:

```text
/home/modeep/aaa/sms-data/raw/sentence/keypoints-selected/
  REAL01/
    NIA_SL_SEN0001_REAL01_F/
      NIA_SL_SEN0001_REAL01_F_000000000000_keypoints.json
      ...
```

디렉터리 이름은 구조 예시이며 해당 문장이 실제 선정된다는 뜻은 아니다.
파일명에 중복된 각도 token이 있으면 canonical sample ID로 정규화한다.

추출 중 선택한 ZIP member의 CRC를 검사한다. 같은 명령을 재실행하면 이미 있는 파일의
크기와 CRC가 모두 일치할 때만 건너뛴다. 기존 파일이 다르면 덮어쓰지 않고 중단한다.
오류나 강제 종료가 있었다면 ZIP을 지우지 말고 성공한 재실행을 확인한다.

정상 종료한 보고서의 `extraction_complete: true`를 확인하고 폴더 용량을 확인한다.

```bash
du -sh /home/modeep/aaa/sms-data/raw/sentence/keypoints-selected
df -h /home/modeep/aaa/sms-data
```

그 뒤 처리한 ZIP만 삭제해도 된다. 제외된 문장은 이 subset에 보관되지 않으므로,
추후 의미 검수나 프레임 복원을 진행하려면 원본 ZIP을 다시 받아야 할 수 있다.

## 다음 ZIP

다음 ZIP 하나를 받은 후 `sentence_zip`을 해당 파일의 절대 경로로 바꾸고,
`sentence_select_args=(...)` 블록을 다시 실행한다. 배열은 선언 당시 경로를 저장하므로
변수만 바꾸고 배열을 재사용하면 이전 ZIP을 다시 처리한다.
그다음 미리보기 → 실제 선택 추출 → 성공 확인 → 처리한 ZIP 삭제를 반복한다.

Validation ZIP도 동일한 도구와 metadata root를 사용한다. ZIP 내부의 REAL17/18을 자동 인식한다.
데이터를 모두 추출하더라도 학습·검증·평가는 사람별로 분리한다.
학습은 REAL01~16 중 REAL06/08 제외, 검증 REAL06/08, 최종 평가 REAL17/18이다.

기존 WORD 전용 `select_keypoints_from_zip.py`와 전체 `unzip`은 이 작업에 사용하지 않는다.
