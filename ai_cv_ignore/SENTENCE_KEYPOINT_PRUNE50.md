# 압축 해제된 문장을 새 50라벨로 제한

대상 라벨: `/home/modeep/aaa/sms-data/manifests/new friendly labels.txt`

대상 데이터: `/home/modeep/aaa/sms-data/raw/sentence/keypoints-selected/`

실행 도구: `/home/modeep/aaa/sms_server/ai/scripts/prune_sentence_labels.py`

## 규칙

- 문장 전체의 모든 gloss가 새 50라벨 안에 있는 표본만 유지한다.
- 허용 목록 밖의 단어가 하나라도 있으면 그 방향의 문장 폴더 전체를 삭제 대상으로 분류한다.
- 문장 안에서 일부 frame이나 OOV 단어만 삭제하지 않는다. 남는 표본의 5방향 데이터는 그대로 유지한다.
- 압축 해제된 raw 폴더만 처리한다. 보관용 tar.zst, morpheme, 기존 추출 보고서는 수정하지 않는다.
- 원래 추출 보고서의 정답과 실제 존재하는 폴더를 대조한다. 모르는 폴더·심볼릭 링크가 있으면 삭제를 중단한다.
- 삭제 대상에 JSON 이외의 메모나 중첩 폴더가 있으면 삭제 전에 중단한다.
- 미리보기 이후 라벨 파일·보고서·폴더 상태가 바뀌면 기존 계획을 적용하지 않고 새 미리보기를 요구한다.

## 1. 미리보기

```bash
python3 /home/modeep/aaa/sms_server/ai/scripts/prune_sentence_labels.py \
  --plan /home/modeep/aaa/sms_server/ai/artifacts/sentence-budget-v1/prune50-preview.json
```

이 명령은 삭제하지 않는다. `keep_angle_samples`와 `delete_angle_samples`,
사람별 통계, `unknown_paths`를 확인한다. 상세 파일에는 삭제 대상의 sample ID와
제외 사유인 `oov_glosses`가 기록된다.

현재 확인한 데이터는 REAL01~08과 REAL17/18이며, REAL09~16은 아직 압축 보관 상태다.
미리보기 시점의 결과는 다음과 같다.

- 유지할 방향별 표본: 29,536개
- 삭제할 방향별 표본: 940개
- 유지할 문장 수행 그룹(SEN + signer): 6,016개
- 유지할 서로 다른 SEN ID: 603개

위 숫자는 현재 풀려 있는 데이터만 센 것이다. 이후 데이터를 더 풀면 다시 계산해야 한다.

## 2. 실제 삭제

미리보기 결과를 확인한 뒤 아래 명령을 실행한다.

```bash
python3 /home/modeep/aaa/sms_server/ai/scripts/prune_sentence_labels.py \
  --plan /home/modeep/aaa/sms_server/ai/artifacts/sentence-budget-v1/prune50-preview.json \
  --apply
```

계획에 포함된 원본 JSON 문장 폴더 중 `keep: false`인 폴더만 삭제한다.
삭제한 raw 파일은 이 명령만으로 되돌릴 수 없다. 해당 사람이 포함된 보관용 압축본이
있다면 다시 복원할 수 있고, 압축본이 없는 데이터는 원본 ZIP을 다시 받아야 할 수 있다.

삭제 결과는 `prune50-preview.applied.json`, 유지한 raw 경로와 정답 목록은
`prune50-preview.retained.jsonl`에 저장된다. 후자는 현재 폴더의 목록이며,
feature·split 필드가 준비된 정식 학습 manifest를 대신하는 파일은 아니다.

## 3. 다음 사람을 추가로 압축 해제한 경우

보관용 압축본은 기존 97라벨 기준이므로 새로 풀면 범위 밖 문장이 다시 생긴다.
새 이름의 계획 파일(예: `prune50-next-preview.json`)로 미리보기와 적용을 다시 실행한다.
이미 적용한 계획을 다시 적용하거나 오래된 계획을 재사용하지 않는다.

데이터 집계는 실제 raw 폴더 또는 새 retained 목록으로 진행한다.
기존 추출 보고서는 과거 추출 이력이므로 삭제 이후에도 97라벨 기준 sample 목록이 남아 있다.
