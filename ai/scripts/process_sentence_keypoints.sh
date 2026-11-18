#!/usr/bin/env bash
# Run explicitly with Bash. Downloads/deletes only when this script is invoked.
set -euo pipefail

start_arg="${1:-}"
end_arg="${2:-${1:-}}"
if [[ ! "$start_arg" =~ ^[0-9]{1,2}$ || ! "$end_arg" =~ ^[0-9]{1,2}$ ]]; then
  echo 'Usage: bash process_sentence_keypoints.sh START END  (1..18, all 5 views)' >&2
  exit 2
fi
start=$((10#$start_arg))
end=$((10#$end_arg))
if (( start < 1 || end > 18 || start > end )); then
  echo 'START and END must be ordered within 1..18.' >&2
  exit 2
fi

data_root="${SENTENCE_DATA_ROOT:-/home/modeep/aaa/sms-data}"
selector="${SENTENCE_SELECTOR:-/home/modeep/aaa/sms_server/ai/src/cv_pipeline/select_sentence_keypoints.py}"
output_root="${SENTENCE_OUTPUT_ROOT:-$data_root/raw/sentence/keypoints-selected}"
reserve_gb="${SENTENCE_RESERVE_GB:-10}"
python3 - "$reserve_gb" <<'PY'
import math, sys
reserve = float(sys.argv[1])
if not math.isfinite(reserve) or reserve < 0:
    raise SystemExit('SENTENCE_RESERVE_GB must be finite and nonnegative.')
PY
shell_tool="$data_root/aihubshell"
if [[ ! -f "$selector" || ! -x "$shell_tool" ]]; then
  echo 'Missing sentence selector or executable aihubshell.' >&2
  exit 1
fi
validation_done=0

for (( person=start; person<=end; person++ )); do
  if (( person >= 17 )); then
    if (( validation_done )); then continue; fi
    validation_done=1
    key=39477
    tag='validation-17-18'
    zip_name='09_real_sen_keypoint.zip'
    report_name='sentence-real17-18-all-angles-extraction.json'
    expected_signers='REAL17,REAL18'
  else
    if (( person == 1 )); then key=39583; else key=$((39583 + person)); fi
    printf -v number '%02d' "$person"
    tag="train-$number"
    zip_name="${number}_real_sen_keypoint.zip"
    report_name="sentence-real${number}-all-angles-extraction.json"
    expected_signers="REAL$number"
  fi

  job="$data_root/staging/sentence-keypoints/$tag"
  report="$data_root/manifests/$report_name"
  mkdir -p "$job" "$data_root/manifests"
  echo "Processing $expected_signers (fileKey $key)"
  mapfile -d '' archives < <(find "$job" -type f -name "$zip_name" -print0)

  if (( ${#archives[@]} == 0 )); then
    if [[ -z "${AIHUB_APIKEY:-}" ]]; then
      echo 'Set AIHUB_APIKEY before downloading.' >&2
      exit 1
    fi
    leftovers=$(find "$job" -type f \( -name '*.part*' -o -name 'download*.tar' \) -print -quit)
    if [[ -n "$leftovers" ]]; then
      echo "Previous download files remain. Inspect before retrying: $job" >&2
      exit 1
    fi
    python3 - "$job" "$reserve_gb" <<'PY'
import shutil, sys
free = shutil.disk_usage(sys.argv[1]).free
required = int(float(sys.argv[2]) * 1e9)
if free < required:
    raise SystemExit(f'Download stopped: {free / 1e9:.1f} GB free; minimum {required / 1e9:g} GB required before downloading.')
PY
    (
      cd "$job"
      # The vendor script otherwise continues after tar/cat failures and may
      # delete the complete outer tar. Stop at the first failed command/pipe.
      bash -e -o pipefail "$shell_tool" -mode d -datasetkey 103 -filekey "$key"
    )
    mapfile -d '' archives < <(find "$job" -type f -name "$zip_name" -print0)
  else
    echo 'Reusing existing ZIP.'
  fi

  if (( ${#archives[@]} != 1 )); then
    echo "Expected exactly one $zip_name under $job; stopping." >&2
    exit 1
  fi
  archive="${archives[0]}"

  python3 - "$archive" <<'PY'
import sys
from pathlib import Path
from zipfile import is_zipfile
p = Path(sys.argv[1])
if not is_zipfile(p):
    raise SystemExit(
        f'Invalid/incomplete ZIP ({p.stat().st_size:,} bytes): {p}\n'
        'Extraction stopped; file retained. Free space or use another disk before repairing/redownloading.'
    )
PY

  python3 "$selector" \
    --zip "$archive" \
    --metadata-root "$data_root/raw/sentence/metadata" \
    --labels "$data_root/manifests/new friendly labels.txt" "$data_root/manifests/word-first-MVP.txt" \
    --output-root "$output_root" \
    --report "$report" \
    --angles D F L R U \
    --reserve-gb "$reserve_gb" \
    --extract

  # Do not trust an old/incomplete report, a wrong signer archive, or an
  # incomplete CRC pass. set -e stops before deletion if any condition fails.
  python3 - "$report" "$archive" "$expected_signers" <<'PY'
import json, sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_text())
valid = (
    r.get('mode') == 'extract'
    and r.get('ready') is True
    and r.get('extraction_complete') is True
    and Path(r.get('zip', '')).resolve() == Path(sys.argv[2]).resolve()
    and sorted(r.get('zip_signers', [])) == sorted(sys.argv[3].split(','))
    and set(r.get('angles', [])) == set('DFLRU')
    and not r.get('missing_requested_angles')
    and all(r.get('selected_angle_counts', {}).get(angle, 0) > 0 for angle in 'DFLRU')
    and r.get('selected_clips', 0) > 0
    and r.get('selected_frames', 0) > 0
    and r.get('written_frames', 0) + r.get('verified_existing_frames', 0) == r.get('selected_frames')
)
if not valid:
    raise SystemExit('Extraction report did not pass verification. ZIP retained.')
print(f"Verified: {r['selected_clips']} clips / {r['selected_frames']} frames")
PY
  rm -- "$archive"
  echo "Deleted completed ZIP: $archive"
  df -h "$data_root"
done

echo 'Requested range completed.'
