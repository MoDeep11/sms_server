# 1~18번 문장 keypoint 다운로드·5방향 선별 추출·ZIP 삭제

실행 도구: `/home/modeep/aaa/sms_server/ai/scripts/process_sentence_keypoints.sh`

## 공간부터 확인

2026-10-20 첫 ZIP의 실제 인덱스를 조사한 결과, 기존 두 라벨 목록으로 선별한 5방향 데이터는
2,993개 angle 표본, 실제 JSON bytes 약 7.45GB, 파일시스템 사용량 약 8.39GB다.
그중 서로 다른 `SEN + signer` 촬영 그룹은 617개다. angle별 표본은 D/F/R/U 각각 601개,
L 589개다. 프레임 번호 불연속 등으로 각 angle의 개수가 다를 수 있다.

첫 signer를 단순히 18배 하면 raw 보관량만 약 151GB이며, 다른 사람의 실제 크기는 다를 수 있다.
여기에 다운로드 tar·분할 파일·병합 ZIP 임시 공간이 필요하다.
**현재 약 120GB 여유 공간으로 18명의 5방향 원본 JSON 전체를 누적 보관하는 계획은 맞지 않는다.**
ZIP을 하나씩 삭제해도 이미 추출한 JSON은 남는다. 전체 완료를 위해서는 추가 저장 공간이나
검증된 압축본/feature로 변환하는 별도 보관 정책이 필요하다. 아래 스크립트는 원본 JSON을
자동 삭제하거나 압축본/feature로 바꾸지 않는다. 공간이 부족하면 작업을 중단한다.

## 선별 대상

- `new friendly labels.txt` + `word-first-MVP.txt`의 합집합, `다리` 제외: 97개 라벨.
- 문장 전체의 gloss가 모두 허용 목록 안에 있어야 한다. 일부 OOV token만 지우지 않는다.
- `눈/팔/찔리다`는 미검수 문장 보류. 내리는 눈, 숫자 8, 양심에 찔리다를 label 문자열만으로 구별할 수 없다.
- D/F/L/R/U 5방향 모두 검사한다. 기존에 확인된 동일 파일은 CRC를 검증하고 재사용한다.
- 빈 정답, 시간 구간 오류, keypoint 누락, 0부터 연속되지 않는 frame 번호는 제외하고 보고서에 기록한다.
- 5방향은 같은 발화의 여러 시점이다. angle별 파일 수를 독립 발화 개수로 세지 않는다.

## 데이터 묶음

| 수행자 | fileKey | 다운로드 파일 |
|---|---|---|
| REAL01 | 39583 | 01_real_sen_keypoint.zip |
| REAL02~16 | 39585~39599 | 02~16_real_sen_keypoint.zip |
| REAL17·18 함께 | 39477 | Validation/09_real_sen_keypoint.zip |

번호는 로컬 `staging/sentence-keypoints/file-tree.txt`에서 확인한 값이다.
필요하면 `/home/modeep/aaa/sms-data/aihubshell -mode l -datasetkey 103`으로 최신 목록을 대조한다.
17과 18은 별도 ZIP 두 개가 아니라 하나의 Validation ZIP을 한 번 처리한다.

## 실행

다운로드가 필요한 새 터미널에서는 API 키를 설정한다.

```bash
read -rsp 'AI Hub API 키: ' AIHUB_APIKEY
echo
export AIHUB_APIKEY
```

먼저 1번만 5방향으로 처리한다. 첫 ZIP이 기존 위치에 있으면 다운로드를 생략한다.
기존 F 데이터는 그대로 검증·재사용하고 나머지 방향을 추가한다.

```bash
bash /home/modeep/aaa/sms_server/ai/scripts/process_sentence_keypoints.sh 1 1
```

이 명령은 다음을 순서대로 수행한다.

1. 이미 받은 해당 ZIP이 있는지 확인한다. 없으면 한 ZIP만 다운로드한다.
2. 두 라벨 목록에 맞는 문장을 5방향으로 선별하고 공간을 확인한다.
3. 선택한 JSON을 추출하면서 ZIP CRC를 검사한다.
4. 성공 보고서, signer, 5방향 처리, 처리한 frame 수를 검증한다.
5. 검증을 통과한 경우에만 방금 처리한 원본 ZIP 하나를 삭제한다.

원본 ZIP에만 남아 있는 OOV/의미 미검수/프레임 불연속 문장은 함께 보관되지 않는다.
추후 복원·검수를 하려면 ZIP을 다시 받을 수 있다.

전체 범위를 처음부터 처리하는 명령:

```bash
bash /home/modeep/aaa/sms_server/ai/scripts/process_sentence_keypoints.sh 1 18
```

**1번을 위에서 이미 완료하고 ZIP도 삭제했다면 `2 18`로 시작한다.**
다시 `1 18`로 실행하면 1번 ZIP부터 재다운로드한다.

```bash
bash /home/modeep/aaa/sms_server/ai/scripts/process_sentence_keypoints.sh 2 18
```

120GB 공간에서 원본을 누적하면 이 명령이 끝까지 완료되지 않을 수 있다.
다운로드 전 기본 여유 공간 기준은 Training·Validation 모두 10GB다.
추출 단계에서는 추출 예상 사용량을 제외해도 여유 공간 10GB가 남아야 한다.
이 기준은 다운로드·병합 중 필요한 실제 임시 공간을 보장하지 않는다.
오류 또는 공간 부족 시 다음 번호로 진행하지 않고 중단한다. 이미 추출한 JSON은 삭제하지 않는다.

추출 결과 위치:

```text
/home/modeep/aaa/sms-data/raw/sentence/keypoints-selected/REAL01~REAL18/
```

성공 보고서 위치:

```text
/home/modeep/aaa/sms-data/manifests/sentence-real01-all-angles-extraction.json
...
/home/modeep/aaa/sms-data/manifests/sentence-real16-all-angles-extraction.json
/home/modeep/aaa/sms-data/manifests/sentence-real17-18-all-angles-extraction.json
```

보고서의 `selected_angle_counts`는 방향별 표본 수, `selected_utterance_groups`는
동일 signer의 여러 방향을 한 번으로 센 발화 그룹 수다.

## 중단 후 재개

기본 최소 여유 공간은 다운로드 전·추출 후 모두 10GB다. `SENTENCE_RESERVE_GB`로
이번 실행의 기준을 명시할 수 있다. 아래 명령은 REAL11~18을 처리하며,
실패하거나 공간 기준에 걸리면 중단한다. 남아 있는 REAL11 ZIP은 재사용한다.

```bash
SENTENCE_RESERVE_GB=10 \
bash /home/modeep/aaa/sms_server/ai/scripts/process_sentence_keypoints.sh 11 18
```

기존 Training 60GB·Validation 88GB 다운로드 제한은 제거됐다.
이 옵션은 18명분 누적 보관 공간 문제를 해결하지 않는다. 실제로 공간이 부족해지면
추가 저장 공간 확보 또는 원본 보관 정책 변경이 필요하다.

예를 들어 REAL05에서 추출 오류로 멈추고 ZIP이 남았다면 오류를 해결한 뒤 `5 18`로 재실행한다.
기존 ZIP과 이미 정상 추출된 frame은 재사용한다.

```bash
bash /home/modeep/aaa/sms_server/ai/scripts/process_sentence_keypoints.sh 5 18
```

다운로드 중단으로 `.part` 또는 `download*.tar`만 남아 있으면 자동 재시도하지 않는다.
해당 작업 폴더의 파일을 확인하고 복구·정리한 뒤 재실행한다.

`No space left on device`가 발생하면 즉시 중단하고 저장 공간부터 확보한다.
기본 10GB 기준은 다운로드를 시작할 최소 조건일 뿐, tar·분할 파일·병합 ZIP의 동시 보관량을
보장하지 않는다. Validation ZIP은 약 23GB 규모이므로 기존 방식의 병합 중 임시 파일만
약 70GB에 이를 수 있다. 추출 결과와 남겨둘 여유 공간도 별도로 필요하다.

배치 도구는 이제 공식 다운로드 스크립트를 오류 즉시 중단 모드로 실행한다.
tar 또는 cat 병합에 실패하면 다음 단계로 넘어가거나 원본 download.tar를 정상 완료 경로에서
삭제하지 않는다. 기존 0바이트/불완전 ZIP은 선별 추출 전에 검사하여 중단하고 그대로 보존한다.
이전 버전에서 출력된 ‘병합 완료’ 메시지만으로 다운로드 성공을 판단하지 않는다.

1~16번의 성공 보고서가 있고 17/18번 Validation에서만 실패했다면 1번부터 다시 실행하지 않는다.
현재 실패 파일의 크기와 무결성을 확인하고 별도 공간을 준비한 뒤 `17 18`로 재개한다.
불완전 ZIP이나 부분 다운로드 파일을 제거할 때도 해당 Validation 작업 폴더만 대상으로 하며,
기존 keypoints-selected 디렉터리의 학습 데이터는 삭제하지 않는다.

추출할 JSON을 별도 디스크에 저장하려면 실행 시 `SENTENCE_OUTPUT_ROOT`를
실제로 쓰기 가능한 별도 디스크의 절대 경로로 지정한다. 다운로드와 보고서는 기존 데이터 폴더에 남는다.
기존 정면 데이터도 함께 사용하려면 기존 데이터를 새 출력 폴더에 모으거나 데이터 경로를 명시적으로 관리한다.

학습은 REAL01~16 중 REAL06/08 제외, 검증은 REAL06/08, 최종 평가는 REAL17/18로 분리한다.
