# REAL01~REAL18: 새 50라벨 문장만 남기는 가이드

사용 라벨은 `/home/modeep/aaa/sms-data/manifests/new friendly labels.txt`의 50개뿐이다.
`word-first-MVP.txt`는 이번 필터에 사용하지 않는다.

## 유지·삭제 기준

- 문장 전체의 모든 gloss가 50라벨 안에 있으면 해당 표본의 frame JSON 전체를 유지한다.
- 목록 밖 단어가 하나라도 있으면 해당 방향의 문장 폴더 전체를 삭제 대상으로 분류한다.
- 일부 OOV 단어나 frame만 지우지 않는다. 75%·50%·25% 포함 기준도 사용하지 않는다.
- REAL01~REAL18의 D/F/L/R/U를 모두 검사한다. 원래 프레임 문제로 제외된 방향을 새로 만들지는 않는다.
- 원본 morpheme, 과거 추출 보고서, `keypoints-archives/*.tar.zst`는 그대로 둔다.

## 현재 데이터 상태

현재 확인 시점에는 REAL01~08과 REAL17/18이 압축 해제돼 있고 REAL09~16은 압축 상태다.
여유 공간은 약 24.7GB다. 아직 압축 속에만 있는 데이터는 raw 폴더 삭제 도구의 대상이 아니다.
현재 풀린 10명분은 이미 새 50라벨 조건을 만족하므로 미리보기의 추가 삭제 대상은 0개이며,
유지할 방향 표본은 29,536개다.
따라서 두 단계를 구분한다.

1. 현재 풀린 사람부터 처리하려면 아래 명령에서 `--require-all-signers`를 생략한다.
2. REAL01~18 전체를 한 번에 처리했다고 확인하려면, 먼저 REAL09~16도 풀고 엄격 모드를 사용한다.

REAL09~16 복원에는 약 65GB가 더 필요하고 50라벨 필터로 빠지는 문장은 일부뿐이므로,
현재 공간에 모두 누적 복원하는 것은 어렵다. 18명 전체를 raw 상태로 보관하려면 추가 공간을 확보한다.
사람별로 처리한 뒤 다시 압축 보관하는 방식도 가능하지만, 이는 모든 raw 폴더를 동시에 보관하는 방식과 다르다.
압축 해제 방법은 [복원 가이드](/home/modeep/aaa/sms_server/SENTENCE_KEYPOINT_ARCHIVES.md)를 따른다.
파일이 일부만 복원된 경우에는 복원부터 정상 완료한다.

## 1. 1~18번 범위 미리보기

```bash
python3 /home/modeep/aaa/sms_server/ai/scripts/prune_sentence_labels.py \
  --plan /home/modeep/aaa/sms_server/ai/artifacts/sentence-budget-v1/prune50-all18-preview.json
```

실제 삭제는 하지 않는다. 출력에서 다음을 확인한다.

- `present_signers`: 현재 풀려 있는 사람
- `missing_signers`: 아직 raw 디렉터리가 없는 사람
- `keep_by_signer`, `delete_by_signer`: 사람별 유지·삭제 방향 표본 수
- `unknown_paths`: 0이어야 적용 가능

상세 계획의 `decisions`에서 `keep: false`인 표본과 `oov_glosses`를 확인할 수 있다.

## 2. 1~18번 전체 삭제 적용

REAL01~18 폴더가 모두 준비된 뒤 **미리보기를 다시 생성하고**, 아래 명령으로 적용한다.

```bash
python3 /home/modeep/aaa/sms_server/ai/scripts/prune_sentence_labels.py \
  --plan /home/modeep/aaa/sms_server/ai/artifacts/sentence-budget-v1/prune50-all18-preview.json \
  --require-all-signers \
  --apply
```

엄격 모드는 18명 중 하나라도 raw 폴더가 없으면 삭제 전에 중단한다.
이는 사람 폴더의 존재 검사이며 개별 frame 복원 무결성 검사를 대신하지는 않는다.
미리보기 이후 데이터·라벨·보고서가 바뀌었어도 중단하고 새 계획을 요구한다.
삭제 대상 안에 메모·하위 폴더·심볼릭 링크 등 예상 밖 파일이 있어도 먼저 중단한다.

## 3. 지금 풀려 있는 분량만 먼저 처리

현재처럼 일부 사람이 압축 상태라면 위 엄격 명령은 실행되지 않는다.
현재 풀린 REAL01~08, REAL17/18부터 정리하려면 같은 계획으로 아래 명령을 실행한다.

```bash
python3 /home/modeep/aaa/sms_server/ai/scripts/prune_sentence_labels.py \
  --plan /home/modeep/aaa/sms_server/ai/artifacts/sentence-budget-v1/prune50-all18-preview.json \
  --apply
```

이 경우 REAL09~16까지 처리 완료한 것으로 세면 안 된다.
나중에 다른 사람을 풀었을 때는 새 계획 파일 이름(예: `prune50-real09-preview.json`)을 사용해
미리보기와 적용을 반복한다. 번호가 파일 이름에 있더라도 명령은 현재 존재하는 raw 폴더 전체를 검사한다.
이미 50라벨로 정리한 폴더는 유지 조건을 만족하므로 다시 삭제되지 않는다.

보관용 압축본은 기존 97라벨 기준이므로, 다시 복원하면 제외했던 문장이 다시 나타날 수 있다.
추가 복원 후에는 새 50라벨 필터를 다시 적용한다. 동일 계획을 중복 적용하지 않는다.

## 4. 결과 확인

적용이 정상 완료되면 아래 파일이 생긴다.

```text
/home/modeep/aaa/sms_server/ai/artifacts/sentence-budget-v1/
  prune50-all18-preview.applied.json
  prune50-all18-preview.retained.jsonl
```

`applied.json`의 `deleted_angle_samples`가 삭제한 방향 표본 수다.
`retained.jsonl`에는 실제 유지된 sample ID·glosses·경로만 기록된다.
줄 수는 유지한 방향별 표본 수이며, 서로 다른 문장 ID 수는 아니다.

```bash
wc -l /home/modeep/aaa/sms_server/ai/artifacts/sentence-budget-v1/prune50-all18-preview.retained.jsonl
df -h /home/modeep/aaa/sms-data
```

기존 추출 완료 보고서는 과거 97라벨 추출 이력이다. 정리 후 현재 raw 데이터 수를 셀 때는
새 retained 목록 또는 실제 폴더를 기준으로 한다. 삭제한 데이터의 압축 백업이 없다면 복원에 재다운로드가 필요하다.
