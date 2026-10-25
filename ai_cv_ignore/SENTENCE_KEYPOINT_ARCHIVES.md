# 문장 keypoint 압축 보관과 복원

보관 폴더:

```text
/home/modeep/aaa/sms-data/raw/sentence/keypoints-archives/
  REAL01.tar.zst
  REAL01.verified.json
  ...
  REAL16.tar.zst
  REAL16.verified.json
```

압축본은 선택한 문장과 5방향의 원본 JSON을 그대로 보관한다. NPZ feature로 변환한 파일은 아니다.
`*.partial`은 미완료 파일이며 복원용 최종 압축본으로 취급하지 않는다.

`*.verified.json`에는 원본 파일 수·용량, 압축본 SHA-256, 원본 대조 검증 결과와
원본 삭제 여부(`raw_removed`)가 기록된다. 압축 시점의 기존 추출 보고서는 그대로 유지한다.
이후 압축 보관한 사람은 성공 보고서가 있더라도 raw 디렉터리가 없을 수 있다.

## 처리 방식

실행 도구는 `ai/scripts/archive_sentence_keypoints.py`다. 사람 한 명씩 순차 처리한다.

1. 원본 파일 수·bytes·문장 폴더 목록을 추출 완료 보고서와 비교한다.
2. tar.zst 압축본을 만든다.
3. 압축본을 읽어 전체 member 목록을 확인하고, 모든 파일의 내용을 원본과 바이트 단위로 대조한다.
4. zstd stream의 무결성, 원본 목록·크기·변경 시각이 그대로인지 확인한다.
5. 압축본 SHA-256과 검증 기록을 저장한다.
6. `--delete-verified-sources`가 지정된 경우 검증된 해당 signer의 raw 폴더만 삭제한다.

검증 실패 시 원본 삭제 단계로 진행하지 않는다. 압축본이 있어도 검증 없이 원본을 정리하지 않는다.

## 한 사람만 복원

예를 들어 REAL01을 복원한다면 먼저 압축본 자체를 검사한다.

```bash
zstd -t /home/modeep/aaa/sms-data/raw/sentence/keypoints-archives/REAL01.tar.zst
```

복원할 원본 크기와 작업 여유 공간을 확보한 뒤 실행한다.

```bash
mkdir -p /home/modeep/aaa/sms-data/raw/sentence/keypoints-selected

tar --use-compress-program=zstd --keep-old-files \
  -xf /home/modeep/aaa/sms-data/raw/sentence/keypoints-archives/REAL01.tar.zst \
  -C /home/modeep/aaa/sms-data/raw/sentence/keypoints-selected
```

압축본 내부에 `REAL01/` 폴더가 포함돼 있으므로 기존 디렉터리 구조로 복원된다.
`--keep-old-files`는 같은 이름의 기존 파일을 덮어쓰지 않는다.
이미 일부 복원한 폴더가 있다면 충돌을 먼저 확인한다.

현재 학습·전처리 코드는 raw JSON 디렉터리를 입력으로 받는다.
압축본을 보관한 상태에서 해당 경로를 그대로 읽을 수는 없다.
필요한 signer만 복원해 feature를 만들거나, 압축본을 읽는 별도 입력 경로를 준비한다.
전체를 한 번에 복원하면 이전 디스크 부족 문제가 반복될 수 있다.

## 17·18번 재개

1~16번 압축·검증·원본 정리 후 실제 여유 공간을 확인한다.
실패한 Validation ZIP은 0바이트로 확인된 경우에만 별도로 정리한다.
그다음 기존 API 키·프록시가 설정된 터미널에서 아래 명령으로 17/18번만 재개한다.

```bash
find /home/modeep/aaa/sms-data/staging/sentence-keypoints/validation-17-18 \
  -type f -name '09_real_sen_keypoint.zip' -size 0 -delete

bash /home/modeep/aaa/sms_server/ai/scripts/process_sentence_keypoints.sh 17 18
```

Validation ZIP은 REAL17/18이 함께 든 파일 하나다. 1번부터 다시 받을 필요가 없다.
