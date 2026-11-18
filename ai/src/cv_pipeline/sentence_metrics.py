"""Versioned alignment-based token F1; one alignment shared by all metrics."""
from __future__ import annotations
from collections import Counter
import numpy as np
from .sequence import edit_alignment

METRIC_VERSION='aligned-gloss-token-v1-sub-del-ins'
BENCHMARK_CONTRACT='sms-sentence-benchmark-v1'
EPSILON='∅'


def aligned_quality(references: list[list[str]], hypotheses: list[list[str]], vocabulary: list[str]) -> dict:
    if len(references)!=len(hypotheses): raise ValueError('unaligned sample counts')
    if len(set(vocabulary))!=len(vocabulary) or EPSILON in vocabulary: raise ValueError('invalid vocabulary')
    if any(g not in vocabulary for sequence in hypotheses for g in sequence): raise ValueError('prediction contains a non-vocabulary token')
    tokens=vocabulary+sorted({g for seq in references+hypotheses for g in seq}-set(vocabulary))
    if EPSILON in tokens: raise ValueError('epsilon must not appear as a gloss')
    indices={g:i for i,g in enumerate(tokens+[EPSILON])}
    matrix=np.zeros((len(indices),len(indices)),dtype=np.int64)
    tp,fp,fn=Counter(),Counter(),Counter(); ops=Counter(); exact=0
    for ref,hyp in zip(references,hypotheses):
        exact+=ref==hyp
        for operation,r,h in edit_alignment(ref,hyp):
            ops[operation]+=1; matrix[indices[r if r is not None else EPSILON],indices[h if h is not None else EPSILON]]+=1
            if operation=='correct': tp[r]+=1
            else:
                if r is not None: fn[r]+=1
                if h is not None: fp[h]+=1
    per_gloss={}
    for g in tokens:
        support=tp[g]+fn[g]; predicted=tp[g]+fp[g]; denom=2*tp[g]+fp[g]+fn[g]
        per_gloss[g]={'tp':tp[g],'fp':fp[g],'fn':fn[g],'support':support,'predicted':predicted,
                      'precision':tp[g]/predicted if predicted else None,'recall':tp[g]/support if support else None,
                      'f1':2*tp[g]/denom if denom else None}
    supported=[g for g in vocabulary if per_gloss[g]['support']>0]
    n=sum(len(ref) for ref in references);s,d,i=ops['substitution'],ops['deletion'],ops['insertion']
    if sum(tp.values())!=ops['correct'] or sum(fn.values())!=s+d or sum(fp.values())!=s+i or int(matrix.sum())!=ops['correct']+s+d+i:
        raise AssertionError('alignment conservation failed')
    result = {'status':'completed' if references and supported else 'no_evaluable_samples','metric_version':METRIC_VERSION,
            'sentences':len(references),'reference_tokens':n,'reference_supported_labels':supported,'reference_supported_label_count':len(supported),
            'aligned_token_macro_f1_ref_supported':sum(per_gloss[g]['f1'] for g in supported)/len(supported) if supported else None,
            'aligned_token_macro_f1_fixed_vocabulary_zero':sum(per_gloss[g]['f1'] or 0 for g in vocabulary)/len(vocabulary) if vocabulary and references else None,
            'unsupported_prediction_count':sum(fp[g] for g in tokens if not per_gloss[g]['support']),
            'wer':(s+d+i)/n if n else None,'substitutions':s,'deletions':d,'insertions':i,
            'sentence_exact_match':exact/len(references) if references else None,
            'per_gloss':per_gloss,'confusion_labels':tokens+[EPSILON],'confusion':matrix.tolist()}
    if len(vocabulary)==50:
        result['aligned_token_macro_f1_fixed50_zero']=result['aligned_token_macro_f1_fixed_vocabulary_zero']
    return result


def quality_scopes(rows: list[dict], vocabulary: list[str]) -> dict:
    if len({r['sample_id'] for r in rows})!=len(rows): raise ValueError('duplicate predictions')
    closed=[r for r in rows if all(g in vocabulary for g in r['reference_glosses'])]
    groups={'closed_all':closed,'closed_multi':[r for r in closed if len(r['reference_glosses'])>=2],
            'closed_single':[r for r in closed if len(r['reference_glosses'])==1]}
    return {k:aligned_quality([r['reference_glosses'] for r in group],[r['predicted_glosses'] for r in group],vocabulary) for k,group in groups.items()}
