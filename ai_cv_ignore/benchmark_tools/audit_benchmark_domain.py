"""Audit the frozen closed-set corpus without modifying features or splits."""
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'ai/artifacts/sentence-benchmark-v1/data/sentences.jsonl'


def main():
    rows = [json.loads(line) for line in MANIFEST.read_text().splitlines()]
    closed = [r for r in rows if r['in_vocabulary']]
    groups = {s: [r for r in closed if r['split'] == s] for s in ('train', 'val', 'test')}
    result = {
        'manifest_sha256': hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        'scope': 'in_vocabulary records in frozen manifest; QA failure retained',
        'splits': {}, 'overlap': {},
    }
    for split, records in groups.items():
        receipts = []
        missing = []
        for r in records:
            path = (MANIFEST.parent / r['features_path']).with_suffix('.meta.json')
            if path.exists():
                receipts.append(json.loads(path.read_text()))
            else:
                missing.append(r['sample_id'])
        fps = [r['effective_fps'] for r in receipts]
        result['splits'][split] = {
            'sentences': len(records), 'multi': sum(len(r['glosses']) > 1 for r in records),
            'signers': sorted({r['signer_id'] for r in records}),
            'source_types': dict(Counter(r['source_type'] for r in records)),
            'feature_sources': dict(Counter(r['feature_source'] for r in receipts)),
            'feature_receipts': len(receipts), 'missing_receipts': missing,
            'effective_fps_p0_p50_p95_p100': np.percentile(fps, [0, 50, 95, 100]).tolist(),
            'duration_sec_p50_p95_max': np.percentile([r['duration_sec'] for r in records], [50, 95, 100]).tolist(),
            'sentence_ids': len({r['sentence_id'] for r in records}),
            'unique_gloss_sequences': len({tuple(r['glosses']) for r in records}),
            'reference_token_support': dict(Counter(g for r in records for g in r['glosses'])),
        }
    for a, b in combinations(groups, 2):
        fields = ('signer_id', 'sample_id', 'utterance_group', 'sentence_id')
        result['overlap'][a + ':' + b] = {
            field: len({r[field] for r in groups[a]} & {r[field] for r in groups[b]}) for field in fields
        }
        targets = {tuple(r['glosses']) for r in groups[a]}
        result['overlap'][a + ':' + b]['later_split_samples_with_gloss_sequence_in_earlier'] = sum(
            tuple(r['glosses']) in targets for r in groups[b])
    output = ROOT / 'ai/config/benchmark-domain-audit-20261028.json'
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
