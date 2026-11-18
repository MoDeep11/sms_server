"""Freeze source-backed closed-vocabulary sentence subsets without deleting OOV tokens."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
from .sequence import read_sentence_manifest, read_gloss_vocabulary, vocabulary_digest, file_sha256
from .sentence_runtime import check_official_signers, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory',type=Path,required=True)
    p.add_argument('--vocabulary',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    vocab,_=read_gloss_vocabulary(a.vocabulary)
    records=read_sentence_manifest(a.inventory)
    check_official_signers(records)
    accepted=[]; exclusions=[]
    for r in records:
        if r['vocabulary_sha256']!=vocabulary_digest(vocab): raise ValueError('vocabulary mismatch')
        reason='oov' if not r['in_vocabulary'] else 'source_missing' if not r.get('source_path') else None
        if reason: exclusions.append({'sample_id':r['sample_id'],'split':r['split'],'reason':reason,'glosses':r['glosses']})
        else: accepted.append(r)
    support=Counter(g for r in accepted if r['split']=='train' for g in r['glosses'])
    if set(vocab)-support.keys(): raise ValueError('unsupported train glosses')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in accepted),encoding='utf-8')
    write_json(a.output.with_suffix('.audit.json'),{
        'inventory_sha256':file_sha256(a.inventory),'manifest_sha256':file_sha256(a.output),
        'vocabulary_bytes_sha256':file_sha256(a.vocabulary),'vocabulary_map_sha256':vocabulary_digest(vocab),
        'candidate_counts':dict(Counter(r['split'] for r in records)),
        'accepted_counts':dict(Counter(r['split'] for r in accepted)),
        'multi_gloss_counts':dict(Counter(r['split'] for r in accepted if len(r['glosses'])>=2)),
        'train_token_support':dict(support),'excluded_counts':dict(Counter(r['reason'] for r in exclusions)),
        'exclusions':exclusions,'coverage_population':'valid morpheme inventory; source-backed closed subset',
    })
    print(json.dumps({'accepted':dict(Counter(r['split'] for r in accepted)), 'multi':dict(Counter(r['split'] for r in accepted if len(r['glosses'])>=2))}))

if __name__=='__main__': main()
