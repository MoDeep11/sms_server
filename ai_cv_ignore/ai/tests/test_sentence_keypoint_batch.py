"""Exercise download/extract/delete ordering with temporary fake tools only."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class BatchTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.script = (Path(__file__).resolve().parents[3] / "ai") / 'scripts/process_sentence_keypoints.sh'
        self.selector = self.root / 'selector.py'
        self.selector.write_text('''import argparse, json, os
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--zip'); p.add_argument('--report'); p.add_argument('--angles', nargs='+')
p.add_argument('--reserve-gb', type=float)
a,_=p.parse_known_args()
z=Path(a.zip)
if os.environ.get('FAKE_SELECTOR_FAILURE') == 'exit': raise SystemExit(3)
signers=['REAL17','REAL18'] if 'validation-17-18' in str(z) else ['REAL'+z.name[:2]]
r=dict(mode='extract', ready=True, extraction_complete=True, zip=str(z.resolve()),
       zip_signers=signers, angles=a.angles, missing_requested_angles=[],
       selected_angle_counts={a:1 for a in a.angles}, selected_clips=5,
       selected_frames=5, written_frames=5, verified_existing_frames=0,
       reserved_free_gb=a.reserve_gb)
if os.environ.get('FAKE_SELECTOR_FAILURE') == 'report': r['extraction_complete']=False
Path(a.report).write_text(json.dumps(r))
''')
        shell = self.root / 'aihubshell'
        shell.write_text('''#!/usr/bin/env bash
if [[ "${FAKE_DOWNLOAD_FAILURE:-}" == "tar" ]]; then
  printf 'test download tar' > download.tar
  false
  printf 'should not merge' > incorrectly-merged.zip
fi
exec python3 - "$@" <<'PY'
import os, sys
from pathlib import Path
from zipfile import ZipFile
key=int(sys.argv[sys.argv.index('-filekey')+1])
root=Path(os.environ['SENTENCE_DATA_ROOT'])
with (root/'downloads.txt').open('a') as f: f.write(str(key)+'\\n')
number = 1 if key == 39583 else 9 if key == 39477 else key-39583
with ZipFile(f'{number:02d}_real_sen_keypoint.zip', 'w') as z:
    z.writestr('fake-frame.json', '{}')
PY
''')
        shell.chmod(0o700)
        # Fake download capacity independently of the workstation's changing
        # free space. All archive and report operations remain temporary.
        bin_dir = self.root / 'bin'
        bin_dir.mkdir()
        python = bin_dir / 'python3'
        python.write_text(f'#!{sys.executable}\n' + '''import os, sys
if len(sys.argv)>1 and sys.argv[1]=='-':
    code=sys.stdin.read()
    sys.argv=sys.argv[1:]
    code=code.replace('free = shutil.disk_usage(sys.argv[1]).free',
                      "free = int(__import__('os').environ.get('FAKE_FREE_BYTES', '1000000000000'))")
    exec(compile(code, '<batch-test>', 'exec'))
else:
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
''')
        python.chmod(0o700)
        self.env = dict(os.environ, SENTENCE_DATA_ROOT=str(self.root),
                        SENTENCE_SELECTOR=str(self.selector), AIHUB_APIKEY='temporary-test-key',
                        PATH=str(bin_dir) + os.pathsep + os.environ['PATH'])
        self.env.pop('SENTENCE_RESERVE_GB', None)

    def call(self, start=1, end=18):
        return subprocess.run(['bash', str(self.script), str(start), str(end)],
                              env=self.env, capture_output=True, text=True)

    def test_range_downloads_validation_once_and_deletes_only_after_success(self):
        result = self.call()
        self.assertEqual(result.returncode, 0, result.stderr)
        keys = (self.root / 'downloads.txt').read_text().splitlines()
        self.assertEqual(keys, ['39583'] + [str(k) for k in range(39585, 39600)] + ['39477'])
        self.assertEqual(list(self.root.rglob('*.zip')), [])
        reports = list((self.root / 'manifests').glob('*all-angles-extraction.json'))
        self.assertEqual(len(reports), 17)
        self.assertTrue(all(set(json.loads(p.read_text())['angles']) == set('DFLRU') for p in reports))
        self.assertTrue(all(json.loads(p.read_text())['reserved_free_gb'] == 10 for p in reports))

    def test_extraction_failure_retains_zip_and_stops_before_next_download(self):
        self.env['FAKE_SELECTOR_FAILURE'] = 'exit'
        result = self.call()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(list(self.root.rglob('*.zip'))), 1)
        self.assertEqual((self.root / 'downloads.txt').read_text().splitlines(), ['39583'])

    def test_one_zip_can_use_an_explicit_reserve_without_changing_default(self):
        self.env['SENTENCE_RESERVE_GB'] = '50'
        result = self.call(11, 11)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.root / 'manifests/sentence-real11-all-angles-extraction.json').read_text())
        self.assertEqual(report['reserved_free_gb'], 50)

    def test_incomplete_report_never_allows_deletion(self):
        self.env['FAKE_SELECTOR_FAILURE'] = 'report'
        result = self.call()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(list(self.root.rglob('*.zip'))), 1)
        self.assertIn('ZIP retained', result.stderr)

    def test_low_download_capacity_stops_before_downloading(self):
        self.env['FAKE_FREE_BYTES'] = '9999999999'
        result = self.call(11, 11)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / 'downloads.txt').exists())

    def test_training_and_validation_download_at_ten_gb(self):
        self.env['FAKE_FREE_BYTES'] = '10000000000'
        for start in (11, 17):
            with self.subTest(start=start):
                result = self.call(start, start)
                self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / 'downloads.txt').read_text().splitlines(), ['39594', '39477'])

    def test_invalid_reserve_stops_before_downloading(self):
        for value in ('nan', '-1', 'invalid'):
            with self.subTest(value=value):
                self.env['SENTENCE_RESERVE_GB'] = value
                result = self.call(11, 11)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((self.root / 'downloads.txt').exists())

    def test_failed_archive_unpack_stops_before_merge_and_retains_download(self):
        self.env['FAKE_DOWNLOAD_FAILURE'] = 'tar'
        result = self.call(17, 18)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(list(self.root.rglob('download.tar'))), 1)
        self.assertEqual(list(self.root.rglob('incorrectly-merged.zip')), [])
        self.assertEqual(list((self.root / 'manifests').glob('*.json')), [])

    def test_empty_existing_zip_is_retained_without_extraction(self):
        job = self.root / 'staging/sentence-keypoints/validation-17-18'
        job.mkdir(parents=True)
        damaged = job / '09_real_sen_keypoint.zip'
        damaged.touch()
        result = self.call(17, 18)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Invalid/incomplete ZIP (0 bytes)', result.stderr)
        self.assertTrue(damaged.exists())
        self.assertFalse((self.root / 'downloads.txt').exists())
        self.assertEqual(list((self.root / 'manifests').glob('*.json')), [])


if __name__ == '__main__':
    unittest.main()
