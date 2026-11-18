"""Preview, then explicitly delete unpacked sentences outside a 50-gloss vocabulary.

Original extraction reports, annotations and compressed archives are preserved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import unicodedata
from collections import Counter
from pathlib import Path

SAMPLE = re.compile(r'NIA_SL_(SEN\d+)_(REAL\d{2})_([DFLRU])')


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_plan(data_root: Path) -> dict:
    data_root = data_root.resolve()
    root = data_root / 'raw/sentence/keypoints-selected'
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f'not a real unpacked-data directory: {root}')
    vocabulary = data_root / 'manifests/new friendly labels.txt'
    raw = vocabulary.read_bytes()
    labels = [unicodedata.normalize('NFC', t.strip()) for t in raw.decode('utf-8-sig').splitlines() if t.strip()]
    if len(labels) != 50 or len(set(labels)) != 50:
        raise ValueError('expected exactly 50 distinct nonempty vocabulary labels')
    allowed = set(labels)
    samples, report_hashes = {}, {}
    for path in sorted((data_root / 'manifests').glob('sentence-real*-all-angles-extraction.json')):
        content = path.read_bytes()
        report = json.loads(content)
        if not report.get('extraction_complete'):
            continue
        report_hashes[str(path)] = digest(content)
        for sample, row in report['samples'].items():
            if sample in samples:
                raise ValueError(f'duplicate extraction report sample: {sample}')
            samples[sample] = row
    if not samples:
        raise ValueError('no completed extraction reports')
    decisions, unknown, present_signers = [], [], []
    for person in sorted(root.iterdir()):
        if person.is_symlink() or not person.is_dir() or not re.fullmatch(r'REAL(?:0[1-9]|1[0-8])', person.name):
            unknown.append(str(person))
            continue
        present_signers.append(person.name)
        for folder in sorted(person.iterdir()):
            match = SAMPLE.fullmatch(folder.name)
            if (folder.is_symlink() or not folder.is_dir() or not match
                    or match[2] != person.name or folder.name not in samples):
                unknown.append(str(folder))
                continue
            row = samples[folder.name]
            glosses = row.get('glosses')
            if not glosses or any(not isinstance(t, str) or not t.strip() for t in glosses):
                raise ValueError(f'invalid target sequence: {folder.name}')
            glosses = [unicodedata.normalize('NFC', t.strip()) for t in glosses]
            oov = sorted(set(glosses) - allowed)
            info = folder.stat()
            decisions.append({
                'sample_id': folder.name, 'relative_path': str(folder.relative_to(root)),
                'glosses': glosses, 'oov_glosses': oov, 'keep': not oov,
                'directory_inode': info.st_ino, 'directory_mtime_ns': info.st_mtime_ns,
            })
    retained = [r for r in decisions if r['keep']]
    deleted = [r for r in decisions if not r['keep']]
    return {
        'data_root': str(data_root), 'raw_root': str(root), 'vocabulary': str(vocabulary),
        'vocabulary_sha256': digest(raw), 'allowed_labels': labels,
        'extraction_report_sha256': report_hashes, 'decisions': decisions, 'unknown_paths': unknown,
        'summary': {
            'keep_angle_samples': len(retained), 'delete_angle_samples': len(deleted),
            'keep_sentence_ids': len({r['sample_id'].split('_')[2] for r in retained}),
            'keep_utterance_groups': len({r['sample_id'].rsplit('_', 1)[0] for r in retained}),
            'keep_by_signer': dict(Counter(r['sample_id'].split('_')[3] for r in retained)),
            'delete_by_signer': dict(Counter(r['sample_id'].split('_')[3] for r in deleted)),
            'unknown_paths': len(unknown),
            'present_signers': present_signers,
            'missing_signers': [f'REAL{i:02d}' for i in range(1, 19) if f'REAL{i:02d}' not in present_signers],
        },
    }


def apply_plan(plan: dict, *, require_all_signers: bool = False) -> dict:
    # Recompute from actual folders and trusted source reports; edited or stale
    # preview plans cannot introduce deletion targets.
    actual = build_plan(Path(plan['data_root']))
    if actual != plan:
        raise ValueError('data, labels or reports changed since preview; generate a fresh plan')
    if require_all_signers and plan['summary']['missing_signers']:
        raise ValueError('not all REAL01..REAL18 directories are unpacked; no deletion performed')
    if plan['unknown_paths']:
        raise ValueError('unknown paths found; no deletion performed; inspect preview')
    root = Path(plan['raw_root'])
    targets = [row for row in plan['decisions'] if not row['keep']]
    # Validate every target before deleting the first one. Never delete notes,
    # nested directories, symlinks, or files other than canonical frame JSONs.
    for row in targets:
        folder = root / row['relative_path']
        frame = re.compile(re.escape(row['sample_id']) + r'_\d+_keypoints\.json')
        for path in folder.iterdir():
            if path.is_symlink() or not path.is_file() or not frame.fullmatch(path.name):
                raise ValueError(f'unexpected file in deletion target; nothing deleted: {path}')
    removed = []
    for row in targets:
        folder = root / row['relative_path']
        if folder.is_symlink() or folder.stat().st_ino != row['directory_inode']:
            raise ValueError(f'target changed; deletion stopped: {folder}')
        shutil.rmtree(folder)
        removed.append(row['sample_id'])
        if len(removed) % 100 == 0:
            print(f'Deleted {len(removed)}/{len(targets)} sample folders', flush=True)
    return {'deleted_angle_samples': len(removed), 'deleted_sample_ids': removed,
            'kept_angle_samples': plan['summary']['keep_angle_samples'],
            'archives_modified': False, 'annotations_modified': False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('/home/modeep/aaa/sms-data'))
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--require-all-signers', action='store_true',
                        help='Stop unless every REAL01..REAL18 directory is unpacked')
    args = parser.parse_args()
    if args.apply:
        plan = json.loads(args.plan.read_text())
        if Path(plan['data_root']) != args.data_root.resolve():
            raise SystemExit('plan data root differs from command data root')
        result_path = args.plan.with_suffix('.applied.json')
        manifest_path = args.plan.with_suffix('.retained.jsonl')
        if result_path.exists() or manifest_path.exists():
            raise SystemExit('apply outputs already exist; use a new preview plan path')
        result = apply_plan(plan, require_all_signers=args.require_all_signers)
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        with manifest_path.open('w') as handle:
            for row in plan['decisions']:
                if row['keep']:
                    handle.write(json.dumps({'sample_id': row['sample_id'], 'glosses': row['glosses'],
                        'keypoint_dir': str(Path(plan['raw_root']) / row['relative_path'])}, ensure_ascii=False) + '\n')
        print(json.dumps({k: v for k, v in result.items() if k != 'deleted_sample_ids'}, ensure_ascii=False, indent=2))
    else:
        plan = build_plan(args.data_root)
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        args.plan.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(plan['summary'], ensure_ascii=False, indent=2))
        print(f'Preview only; nothing deleted. Plan: {args.plan}')
        if args.require_all_signers and plan['summary']['missing_signers']:
            raise SystemExit('Some REAL01..REAL18 directories are not unpacked; inspect missing_signers.')


if __name__ == '__main__':
    main()
