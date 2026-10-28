"""Preserve user-confirmed sentence question labels without changing old data.

User confirmation, 2026-10-28: a question tag applies to the whole sentence;
missing/empty tags mean non-question and the annotations match the video.
This script prepares labels only. It never trains or selects a model.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'ai/artifacts/sentence-benchmark-v1/data/sentences.jsonl'
OUTPUT = ROOT / 'ai/artifacts/openpose15fps-question-v1/labels.jsonl'
CONTRACT = ROOT / 'ai/config/question-label-contract-20261028.json'
QUESTION_TAGS = {'1형태소 의문사 없는 의문형', '1형태소 의문사 있는 의문형'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUTPUT.exists() or CONTRACT.exists():
        raise FileExistsError('Use a new version; existing labels/contracts are immutable')
    records = [json.loads(line) for line in MANIFEST.read_text().splitlines()]
    labels = []
    counts = {split: Counter() for split in ('train', 'val', 'test')}
    tag_counts = Counter()
    for record in records:
        annotation = Path(record['morpheme_path'])
        if sha(annotation) != record['annotation_sha256']:
            raise ValueError('Annotation changed: ' + record['sample_id'])
        document = json.loads(annotation.read_text())
        tags = set()
        for entry in document['data']:
            for attribute in entry['attributes']:
                values = attribute.get('attribute', [])
                if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
                    raise ValueError('Malformed nonmanual annotation')
                tags.update(v.strip() for v in values if v.strip())
        if tags - QUESTION_TAGS:
            raise ValueError('Unreviewed nonmanual tag: ' + repr(tags - QUESTION_TAGS))
        is_question = bool(tags)
        labels.append({
            'sample_id': record['sample_id'], 'sentence_id': record['sentence_id'],
            'signer_id': record['signer_id'], 'split': record['split'],
            'is_question': is_question, 'question_tags': sorted(tags),
            'annotation_sha256': record['annotation_sha256'],
            'label_contract': 'sentence-question-user-confirmed-v1',
        })
        bucket = counts[record['split']]
        bucket['total'] += 1
        bucket['positive' if is_question else 'negative'] += 1
        if is_question:
            bucket['single_gloss_positive' if len(record['glosses']) == 1 else 'multi_gloss_positive'] += 1
            tag_counts.update(tags)
    if len({r['sample_id'] for r in labels}) != len(labels):
        raise ValueError('Duplicate sample labels')
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        if ({r['signer_id'] for r in labels if r['split'] == a}
                & {r['signer_id'] for r in labels if r['split'] == b}):
            raise ValueError('Signer leakage')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open('x') as handle:
        for row in labels:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    contract = {
        'version': 'sentence-question-user-confirmed-v1', 'confirmed_date_kst': '2026-10-28',
        'authority': 'explicit user confirmation in this task',
        'semantics': {
            'positive': 'any listed question tag means the whole sentence is a question',
            'negative': 'missing or empty nonmanual question tag means non-question',
            'video_agreement': 'confirmed by user; no new video review performed by this script',
            'scope': 'current frozen 10630-sentence corpus; not a global annotation rule for other corpora',
        },
        'question_tags': sorted(QUESTION_TAGS), 'manifest_sha256': sha(MANIFEST),
        'labels_path': str(OUTPUT.relative_to(ROOT)), 'labels_sha256': sha(OUTPUT),
        'script_sha256': sha(Path(__file__)),
        'split_counts': {k: dict(v) for k, v in counts.items()}, 'tag_counts': dict(tag_counts),
        'metadata_not_model_inputs': ['sample_id', 'sentence_id', 'signer_id', 'question_tags'],
        'evaluation_policy': 'fit on train; development/calibration/selection on separate development data; test is evaluation only',
        'training_status': 'labels_prepared_only; no classifier or 15fps feature generation has run',
    }
    CONTRACT.write_text(json.dumps(contract, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(contract['split_counts'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
