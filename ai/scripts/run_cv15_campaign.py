"""Reproducible OpenPose15 evaluation; auxiliary fitting never reads test.

Run master with .venv/bin/python. Model subprocesses use ai/.venv-gpu.
All original experiments are immutable inputs. Runtime needs no scikit-learn.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'ai/src'))
OUT = Path(os.environ.get('SMS_CV15_OUTPUT',ROOT / 'ai/artifacts/cv15-final-v1'))
ADAPTATION = os.environ.get('SMS_CV15_ADAPTATION','native15')
QUESTION_VERSION = os.environ.get('SMS_CV15_QUESTION_FEATURE','canonical74-face-eye-local-pool3-v1')
BASE = ROOT / 'ai/artifacts/sentence-benchmark-v1/data'
SOURCES = {'bilstm': 'sentence-bilstm-gpu-benchmark-v1',
           'tcn': 'sentence-tcn-gpu-benchmark-v1', 'stgcn': 'sentence-stgcn-gpu-seed42-v1'}
SEEDS = (42, 123, 2026)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def jsonl(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    tmp.write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in rows))
    tmp.replace(path)


def load_rows():
    return [json.loads(l) for l in (OUT / 'data/manifest.jsonl').read_text().splitlines()]


def checkpoint(model, seed):
    source = ROOT / 'ai/artifacts' / SOURCES[model]
    row = next(r for r in read(source / 'reports/summary.json')['rows'] if r['seed'] == seed)
    return Path(row.get('source_root', source)) / f'runs/{model}/seed-{seed}/best.pt'


def feature(row):
    import numpy as np
    with np.load(OUT / row['features_path'], allow_pickle=False) as z:
        return z['features'].copy()


def prepare():
    import numpy as np
    from cv_pipeline.cv_result import resample_cached_features, face_summary, TIME_POLICY_15
    contract = read(ROOT / 'ai/config/question-label-contract-20261028.json')
    if sha(BASE / 'sentences.jsonl') != contract['manifest_sha256']:
        raise ValueError('Frozen manifest changed')
    labels_path = ROOT / contract['labels_path']
    if sha(labels_path) != contract['labels_sha256']:
        raise ValueError('Question labels changed')
    labels = {r['sample_id']: r for r in map(json.loads, labels_path.read_text().splitlines())}
    records = list(map(json.loads, (BASE / 'sentences.jsonl').read_text().splitlines()))
    def build(record):
        path = BASE / record['features_path']
        row = {**record, 'is_question': labels[record['sample_id']]['is_question'],
               'features_path': f"data/features/{record['sample_id']}.npz", 'source': 'aihub_openpose',
               'nominal_fps': 15, 'sampling_policy': TIME_POLICY_15}
        if not path.exists():
            if record['sample_id'] != 'NIA_SL_SEN0734_REAL17_F':
                raise ValueError('Unexpected missing original feature')
            return {**row, 'input_status': 'qa_rejected', 'reason': 'preserved original source QA failure'}, None
        receipt = read(path.with_suffix('.meta.json'))
        if sha(path) != receipt['feature_sha256']:
            raise ValueError('Original feature hash changed')
        with np.load(path, allow_pickle=False) as z:
            values, times = resample_cached_features(z['features'], z['timestamp_sec'])
        observed = float((values[:, 296:370] > .5).any(1).mean())
        target = OUT / row['features_path']; target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with target.with_suffix('.partial').open('wb') as f:
                np.savez_compressed(f, features=values, frame_mask=np.ones(len(values), bool),
                                    landmark_mask=values[:, 296:370], timestamp_sec=times,
                                    schema_version='canonical74-common2d-v1', feature_version='common2d74-v1',
                                    input_fps=15., input_source='aihub_openpose', time_policy=TIME_POLICY_15)
            target.with_suffix('.partial').replace(target)
        vector, quality = face_summary(values)
        row.update(input_status='ok' if observed >= .8 else 'qa_rejected',
                   frames=len(values), observed_fraction=observed,
                   source_npz_sha256=receipt['feature_sha256'], feature_sha256=sha(target), **quality)
        write(target.with_suffix('.meta.json'), row)
        return row, vector
    result = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for index, pair in enumerate(executor.map(build, records), 1):
            result.append(pair)
            if index % 500 == 0:
                print('prepared', index, '/', len(records), flush=True)
    jsonl(OUT / 'data/manifest.jsonl', [r for r, _ in result])
    vectors = [v if v is not None else np.zeros(505) for _, v in result]
    np.savez_compressed(OUT / 'data/face-summary.npz', values=np.stack(vectors),
                        valid=np.asarray([v is not None and r['input_status'] == 'ok' for r, v in result]))
    write(OUT / 'data/preparation.json', {
        'source_manifest_sha256': sha(BASE / 'sentences.jsonl'), 'manifest_sha256': sha(OUT / 'data/manifest.jsonl'),
        'label_contract_sha256': sha(ROOT / 'ai/config/question-label-contract-20261028.json'),
        'sampling_policy': TIME_POLICY_15, 'rows': len(result),
        'qa_rejections': [r['sample_id'] for r, _ in result if r['input_status'] != 'ok'],
        'face_rejections': sum(v is None for _, v in result),
        'note': 'Spatial source-rate normalization retained; 15fps time selection then delta recomputation. No detector inference.'})


def metrics(y, probabilities, threshold=.5):
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y, int); p = np.asarray(probabilities, float); pred = p >= threshold
    tp = int(((y == 1) & pred).sum()); fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum()); tn = int(((y == 0) & ~pred).sum())
    ece = 0.
    for lower in np.arange(0, 1, .1):
        selected = (p >= lower) & (p < lower + .1 if lower < .9 else p <= 1)
        if selected.any(): ece += selected.mean() * abs(y[selected].mean() - p[selected].mean())
    return {'n': len(y), 'positive': int(y.sum()), 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'precision': tp / max(tp + fp, 1), 'recall': tp / max(tp + fn, 1),
            'f1': 2 * tp / max(2 * tp + fp + fn, 1), 'false_positive_rate': fp / max(fp + tn, 1),
            'accuracy': (tp + tn) / max(len(y), 1), 'brier': float(np.mean((p-y)**2)), 'ece10': float(ece),
            'average_precision': float(average_precision_score(y, p)) if y.sum() else None,
            'roc_auc': float(roc_auc_score(y, p)) if len(set(y)) == 2 else None}


def fit_logistic(x, y, *, c=.1, balanced=False):
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from cv_pipeline.cv_result import portable_probability
    x = np.asarray(x, float); y = np.asarray(y, int)
    if len(set(y)) < 2:
        return None
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=c, max_iter=2000, class_weight='balanced' if balanced else None,
                               random_state=42).fit(scaler.transform(x), y)
    output = {'kind': 'logistic', 'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
              'weights': model.coef_[0].tolist(), 'bias': float(model.intercept_[0])}
    expected = model.predict_proba(scaler.transform(x[:100]))[:, 1]
    assert np.allclose(expected, [portable_probability(output, v) for v in x[:100]], atol=1e-10)
    return output


def best_threshold(y, p):
    import numpy as np
    y=np.asarray(y,int);p=np.asarray(p,float);choices=[]
    for threshold in np.unique(p):
        predicted=p>=threshold;tp=int(((y==1)&predicted).sum());fp=int(((y==0)&predicted).sum())
        fn=int(((y==1)&~predicted).sum());tn=int(((y==0)&~predicted).sum())
        choices.append((2*tp/max(2*tp+fp+fn,1),-fp/max(fp+tn,1),tp/max(tp+fp,1),float(threshold)))
    selected=max(choices)[3]
    return metrics(y,p,selected),selected


def train_question():
    import numpy as np
    from sklearn.tree import DecisionTreeClassifier, export_text
    from cv_pipeline.cv_result import portable_probability, logit_score, QUESTION_FEATURE_VERSION, question_summary
    rows = load_rows()
    face_file='face-summary-relative.npz' if 'relative-face' in QUESTION_VERSION else 'face-summary.npz'
    with np.load(OUT / 'data'/face_file, allow_pickle=False) as z:
        x, valid = z['values'], z['valid']
    y = np.asarray([r['is_question'] for r in rows], int)
    # Validate cached training vectors against the maintained runtime before fit.
    for index in np.flatnonzero(valid & np.asarray([r['split']!='test' for r in rows]))[::100]:
        actual,_=question_summary(feature(rows[index]),QUESTION_VERSION)
        if actual is None or not np.allclose(actual,x[index],atol=2e-5,rtol=1e-5):
            raise ValueError('Face summary cache/runtime mismatch')
    train = np.asarray([r['split'] == 'train' for r in rows]) & valid
    cal = np.asarray([r['signer_id'] == 'REAL06' for r in rows]) & valid
    dev = np.asarray([r['signer_id'] == 'REAL08' for r in rows]) & valid
    candidates = []
    for c in (.001, .01, .1, 1.):
        candidates.append((f'logistic-C{c}', fit_logistic(x[train], y[train], c=c, balanced=True), None))
    for depth in (2, 3, 4):
        tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, class_weight='balanced', random_state=42).fit(x[train], y[train])
        t = tree.tree_; positive = t.value[:, 0, 1] / t.value[:, 0].sum(1)
        model = {'kind': 'tree', 'left': t.children_left.tolist(), 'right': t.children_right.tolist(),
                 'feature': t.feature.tolist(), 'threshold': t.threshold.tolist(), 'probability': positive.tolist()}
        assert np.allclose(tree.predict_proba(x[dev])[:, 1], [portable_probability(model, v) for v in x[dev]])
        candidates.append((f'tree-depth{depth}', model, export_text(tree)))
    from sklearn.ensemble import RandomForestClassifier
    for depth in (4,6,8):
        forest=RandomForestClassifier(n_estimators=128,max_depth=depth,min_samples_leaf=5,
                                       max_features=.5,class_weight='balanced_subsample',
                                       random_state=42,n_jobs=4).fit(x[train],y[train])
        trees=[]
        for estimator in forest.estimators_:
            t=estimator.tree_;positive=t.value[:,0,1]/t.value[:,0].sum(1)
            trees.append({'kind':'tree','left':t.children_left.tolist(),'right':t.children_right.tolist(),
                          'feature':t.feature.tolist(),'threshold':t.threshold.tolist(),'probability':positive.tolist()})
        model={'kind':'forest','trees':trees}
        assert np.allclose(forest.predict_proba(x[dev])[:30,1],
                           [portable_probability(model,v) for v in x[dev][:30]],atol=1e-10)
        candidates.append((f'forest-depth{depth}',model,None))
    evaluations = []
    for name, model, rules in candidates:
        raw_cal = [portable_probability(model, v) for v in x[cal]]
        calibrator = fit_logistic([logit_score(p) for p in raw_cal], y[cal], c=1.)
        p = [portable_probability(calibrator, logit_score(portable_probability(model, v))) for v in x[dev]]
        score, threshold = best_threshold(y[dev], p)
        evaluations.append({'name': name, 'model': model, 'calibrator': calibrator, 'threshold': threshold,
                            'development': score, 'rules': rules})
    chosen = max(evaluations, key=lambda e: (e['development']['f1'], -e['development']['false_positive_rate'],
                                            e['name'].startswith('logistic')))
    chosen['feature_version'] = QUESTION_VERSION
    chosen['fit_signers'] = sorted({r['signer_id'] for r in rows if r['split'] == 'train'})
    chosen['calibration_signers'] = ['REAL06']; chosen['selection_signers'] = ['REAL08']
    import sklearn,torch
    chosen['training_environment']={'python':sys.version.split()[0],'scikit_learn':sklearn.__version__,
                                    'numpy':np.__version__,'torch':torch.__version__}
    write(OUT / 'question/model.json', chosen)
    write(OUT / 'question/development.json', {'candidates': [{k:v for k,v in e.items() if k not in ('model','calibrator','rules')} for e in evaluations],
                                             'selected': chosen['name'], 'train_samples': int(train.sum()),
                                             'calibration_samples': int(cal.sum()), 'development_samples': int(dev.sum())})
    for e in evaluations:
        if e['rules']:
            (OUT / f"question/{e['name']}-rules.txt").write_text(e['rules'])
    print('Selected question:', chosen['name'], chosen['development'], flush=True)


def infer(model, seed, split):
    import torch
    from cv_pipeline.sentence_runtime import load_sentence_checkpoint
    from cv_pipeline.cv_result import ctc_scores,restore_training_timebase
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    if split=='test':
        frozen=read(OUT/'frozen-test.json')
        profile_path=OUT/f'profiles/{model}-seed-{seed}.json'
        if frozen['profiles'][profile_path.name]!=sha(profile_path):
            raise ValueError('Test profile changed after freezing')
        if frozen['question_sha256']!=sha(OUT/'question/model.json'):
            raise ValueError('Question model changed after freezing')
    network, ckpt = load_sentence_checkpoint(checkpoint(model, seed), torch.device('cuda'))
    ids = {i:g for g,i in ckpt['gloss_to_id'].items()}
    rows = [r for r in load_rows() if r['split'] == split]
    result = []
    with torch.inference_mode():
        for index, row in enumerate(rows):
            out = {k:row[k] for k in ('sample_id','signer_id','glosses','is_question','input_status')}
            if row['input_status'] != 'ok':
                out.update(predicted_glosses=[], scores=None)
            else:
                x = feature(row)
                if ADAPTATION=='restore30':x=restore_training_timebase(x)
                tensor = torch.from_numpy(x).unsqueeze(0).cuda()
                logits = network(tensor, torch.ones(1,len(x),dtype=torch.bool,device='cuda'))[0]
                score = ctc_scores(logits, ids, row['observed_fraction'])
                out.update(predicted_glosses=score['predicted_glosses'], scores=score)
            result.append(out)
            if index % 300 == 0: print(model, seed, split, index, flush=True)
    jsonl(OUT / f'predictions/{model}/seed-{seed}/{split}.jsonl', result)


def score_labels(row):
    from cv_pipeline.sequence import edit_alignment
    values = []
    for operation, _, hypothesis in edit_alignment(row['glosses'], row['predicted_glosses']):
        if hypothesis is not None: values.append(int(operation == 'correct'))
    assert len(values) == len(row['scores']['tokens'])
    return values


def calibrate(model, seed):
    from cv_pipeline.cv_result import portable_probability
    rows = list(map(json.loads, (OUT / f'predictions/{model}/seed-{seed}/val.jsonl').read_text().splitlines()))
    cal = [r for r in rows if r['signer_id'] == 'REAL06' and r['scores'] is not None]
    dev = [r for r in rows if r['signer_id'] == 'REAL08' and r['scores'] is not None]
    token_x = [t['score_features'] for r in cal for t in r['scores']['tokens']]
    token_y = [v for r in cal for v in score_labels(r)]
    token = fit_logistic(token_x, token_y, c=.1)
    sentence = fit_logistic([r['scores']['sequence_features'] for r in cal],
                            [r['glosses'] == r['predicted_glosses'] for r in cal], c=.1)
    profile = {'version': 'cv-result-profile-v1', 'model_name': model, 'seed': seed,
               'input_adaptation':ADAPTATION,
               'checkpoint_sha256': sha(checkpoint(model, seed)), 'nominal_fps': 15,
               'calibration_signers': ['REAL06'], 'selection_signers': ['REAL08'],
               'token_calibrator': token, 'sentence_calibrator': sentence,
               'question': read(OUT / 'question/model.json'), 'abstention_threshold': None}
    p = [portable_probability(sentence, r['scores']['sequence_features']) for r in dev] if sentence else []
    if p:
        import numpy as np
        y = np.asarray([r['glosses'] == r['predicted_glosses'] for r in dev], int); probs=np.asarray(p)
        choices=[]
        for threshold in np.linspace(0,1,101):
            accepted=probs>=threshold
            if accepted.mean()>=.8:
                choices.append((float(y[accepted].mean()),float(accepted.mean()),float(threshold)))
        profile['abstention_threshold']=max(choices)[2]
    write(OUT / f'profiles/{model}-seed-{seed}.json', profile)
    write(OUT / f'calibration/{model}-{seed}-development.json', {
        'calibration_sentences': len(cal), 'calibration_tokens': len(token_y),
        'development_sentences': len(dev), 'sequence': metrics(y,p) if p else None,
        'threshold': profile['abstention_threshold'], 'threshold_policy': 'maximize accepted exact accuracy with development coverage>=0.8'})
    if len(list((OUT/'profiles').glob('*.json')))==9 and not os.environ.get('SMS_CV15_EXTERNAL_SUPERVISOR'):
        # Development-only extension: the first simple baseline had low recall.
        # Refit all declared candidates before freezing any test configuration.
        train_question()
        from cv_pipeline.sentence_metrics import aligned_quality
        from cv_pipeline.sequence import read_gloss_vocabulary
        vocabulary,_=read_gloss_vocabulary(ROOT/'ai/config/sentence-new-friendly50-v1-labels.txt')
        candidates=[]
        for name in SOURCES:
            quality=[]
            for candidate_seed in SEEDS:
                path=OUT/f'predictions/{name}/seed-{candidate_seed}/val.jsonl'
                selected=[r for r in map(json.loads,path.read_text().splitlines())
                          if r['signer_id']=='REAL08' and len(r['glosses'])>1]
                quality.append(aligned_quality([r['glosses'] for r in selected],
                                               [r['predicted_glosses'] for r in selected],list(vocabulary)))
            candidates.append({'model':name,'mean_multi_wer':statistics.mean(r['wer'] for r in quality),
                               'mean_multi_f1':statistics.mean(r['aligned_token_macro_f1_ref_supported'] for r in quality)})
        chosen=min(candidates,key=lambda r:(r['mean_multi_wer'],-r['mean_multi_f1'],r['model']))
        write(OUT/'selection.json',{'default_model':chosen['model'],'candidates':candidates,
                                   'source':'REAL08 development only; mean3seeds multi WER, then F1, then name'})
        for path in (OUT/'profiles').glob('*.json'):
            value=read(path);value['question']=read(OUT/'question/model.json')
            value['default_model']=chosen['model'];value['selection_sha256']=sha(OUT/'selection.json');write(path,value)


def latency(model, scope, index):
    import numpy as np
    import torch
    from cv_pipeline.sentence_runtime import load_sentence_checkpoint, environment
    from cv_pipeline.sequence import decode_glosses
    from cv_pipeline.cv_result import enriched_result,restore_training_timebase
    from cv_pipeline.benchmark_sentence_latency import timed_ms, distribution
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    network, ckpt = load_sentence_checkpoint(checkpoint(model,42), torch.device('cuda'))
    ids={i:g for g,i in ckpt['gloss_to_id'].items()}; profile=read(OUT/f'profiles/{model}-seed-42.json')
    population=[r for r in load_rows() if r['split']=='val' and r['input_status']=='ok']
    boundaries=np.percentile([r['frames'] for r in population],[50,95])
    def bucket(r): return 'short' if r['frames']<=boundaries[0] else 'medium' if r['frames']<=boundaries[1] else 'long'
    def recognize(x):
        model_x=restore_training_timebase(x) if ADAPTATION=='restore30' else x
        tensor=torch.from_numpy(model_x).unsqueeze(0).cuda()
        logits=network(tensor,torch.ones(1,len(model_x),dtype=torch.bool,device='cuda'))
        if scope=='gloss': return decode_glosses(logits,torch.tensor([len(model_x)]),ids)
        return enriched_result(x,logits[0],ids,profile,'aihub_openpose')
    raw=[]
    with torch.inference_mode():
        recognize(feature(population[0]));torch.cuda.synchronize()
        for group in ('short','medium','long'):
            candidates=sorted([r for r in population if bucket(r)==group],key=lambda r:(r['frames'],r['sample_id']))
            positions=np.linspace(0,len(candidates)-1,min(20,len(candidates))).round().astype(int)
            prepared=[(candidates[i],feature(candidates[i])) for i in positions]
            for repeat in range(120):
                row,x=prepared[repeat%len(prepared)];_,ms=timed_ms(lambda:recognize(x),torch.device('cuda'))
                if repeat>=20:raw.append({'sample_id':row['sample_id'],'panel':'balanced','bucket':group,'latency_ms':ms})
        for row in population:
            x=feature(row);_,ms=timed_ms(lambda:recognize(x),torch.device('cuda'))
            raw.append({'sample_id':row['sample_id'],'panel':'actual_val','bucket':bucket(row),'latency_ms':ms})
    target=OUT/f'latency/{model}/{scope}/process-{index}'
    jsonl(target/'trials.jsonl',raw)
    write(target/'latency.json',{'scope':scope,'device':'cuda','runtime':'eager','precision':'FP32','batch_size':1,
                               'concurrency':1,'cpu_threads':4,'interop_threads':1,'warmups_per_bucket':20,
                               'trials_per_bucket':100,'preceding_same_request_forward':False,
                               'checkpoint_sha256':sha(checkpoint(model,42)), 'profile_sha256':sha(OUT/f'profiles/{model}-seed-42.json'),
                               'raw_sha256':sha(target/'trials.jsonl'),'environment':environment(),
                               'actual_val':distribution([r['latency_ms'] for r in raw if r['panel']=='actual_val']),
                               'balanced':distribution([r['latency_ms'] for r in raw if r['panel']=='balanced']),
                               'session_e2e_ms':None})


def verify_export(model):
    import numpy as np
    import torch
    from cv_pipeline.sequence import decode_glosses
    from cv_pipeline.cv_result import restore_training_timebase
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    source=ROOT/'ai/artifacts'/SOURCES[model]
    export=source/f'exports/{model}/seed-42/model-scripted.pt'
    network=torch.jit.load(str(export),map_location='cuda').eval()
    vocab=read(export.parent/'vocabulary.json');ids={i:g for g,i in vocab.items()}
    lookup={r['sample_id']:r for r in load_rows()};counts={}
    with torch.inference_mode():
        for split in ('val','test'):
            rows=list(map(json.loads,(OUT/f'predictions/{model}/seed-42/{split}.jsonl').read_text().splitlines()))
            checked=0
            for r in rows:
                if r['input_status']!='ok':continue
                x=feature(lookup[r['sample_id']])
                if ADAPTATION=='restore30':x=restore_training_timebase(x)
                tensor=torch.from_numpy(x).unsqueeze(0).cuda();length=torch.tensor([len(x)])
                result=decode_glosses(network(tensor,length),length,ids)[0]
                if result!=r['predicted_glosses']:raise ValueError('Export differs on '+r['sample_id'])
                checked+=1
            counts[split]=checked
    write(OUT/f'verification/{model}-export.json',{'identical_gloss_arrays':True,'counts':counts,'export_sha256':sha(export)})


def summarize():
    import numpy as np
    from cv_pipeline.cv_result import portable_probability, logit_score
    from cv_pipeline.sentence_metrics import aligned_quality
    q=read(OUT/'question/model.json');allrows=load_rows()
    face_file='face-summary-relative.npz' if 'relative-face' in q['feature_version'] else 'face-summary.npz'
    with np.load(OUT/'data'/face_file,allow_pickle=False) as z:faces,valid=z['values'],z['valid']
    qt=[];qp=[]
    for index,r in enumerate(allrows):
        if r['split']=='test' and valid[index]:
            p=portable_probability(q['model'],faces[index]);p=portable_probability(q['calibrator'],logit_score(p))
            qt.append(r['is_question']);qp.append(p)
    qmetrics=metrics(qt,qp,q['threshold']);qmetrics['total_test']=1187;qmetrics['unavailable']=1187-len(qt)
    results=[]
    for model in SOURCES:
        source=read(ROOT/'ai/artifacts'/SOURCES[model]/'reports/summary.json')
        for seed in SEEDS:
            path=OUT/f'predictions/{model}/seed-{seed}/test.jsonl'
            rows=list(map(json.loads,path.read_text().splitlines()));profile=read(OUT/f'profiles/{model}-seed-{seed}.json')
            # Canonical vocabulary order is a frozen asset, not a test-derived label list.
            size=next(r['size'] for r in source['rows'] if r['seed']==seed)
            vocab=read(Path(size['files'][1]['path']))
            scopes={}
            for scope,selected in [('all',rows),('multi',[r for r in rows if len(r['glosses'])>1]),('single',[r for r in rows if len(r['glosses'])==1])]:
                scores=aligned_quality([r['glosses'] for r in selected],[r['predicted_glosses'] for r in selected],list(vocab))
                scopes[scope]={k:scores[k] for k in ['sentences','wer','sentence_exact_match','aligned_token_macro_f1_ref_supported','substitutions','deletions','insertions']}
            usable=[r for r in rows if r['scores'] is not None]
            sy=[int(r['glosses']==r['predicted_glosses']) for r in usable]
            raw=[r['scores']['raw_score'] for r in usable]
            cp=[portable_probability(profile['sentence_calibrator'],r['scores']['sequence_features']) for r in usable]
            ty=[v for r in usable for v in score_labels(r)]
            tr=[t['raw_score'] for r in usable for t in r['scores']['tokens']]
            tp=[portable_probability(profile['token_calibrator'],t['score_features']) for r in usable for t in r['scores']['tokens']]
            calibration={'sequence_raw':metrics(sy,raw),'token_raw':metrics(ty,tr),
                         'sequence_calibrated':metrics(sy,cp) if None not in cp else None,
                         'token_calibrated':metrics(ty,tp) if None not in tp else None,
                         'qa_unavailable':len(rows)-len(usable)}
            if None not in cp:
                accepted=np.asarray(cp)>=profile['abstention_threshold']
                calibration['acceptance']={'threshold':profile['abstention_threshold'],'coverage_valid':float(accepted.mean()),
                                            'coverage_all':float(accepted.sum()/len(rows)),
                                            'exact_accuracy_accepted':float(np.asarray(sy)[accepted].mean()) if accepted.any() else None}
            results.append({'model':model,'seed':seed,'quality':scopes,'calibration':calibration,
                            'checkpoint_sha256':sha(checkpoint(model,seed)),'predictions_sha256':sha(path),
                            'profile_sha256':sha(OUT/f'profiles/{model}-seed-{seed}.json'),
                            'deployment_base_bytes':size['deployment_package_bytes'],
                            'aux_profile_bytes':(OUT/f'profiles/{model}-seed-{seed}.json').stat().st_size})
    latency_results={}
    for model in SOURCES:
        latency_results[model]={}
        for scope in ('gloss','cv_result'):
            values=[read(OUT/f'latency/{model}/{scope}/process-{i}/latency.json') for i in range(3)]
            latency_results[model][scope]={key:{'process_values':[v['actual_val'][key] for v in values],
                                                 'process_median':statistics.median(v['actual_val'][key] for v in values)} for key in ('p50_ms','p95_ms')}
    summary={'status':'completed_with_input_failure','completed_utc':datetime.now(timezone.utc).isoformat(),
             'protocol':read(OUT/'protocol.json'),'data':read(OUT/'data/preparation.json'),'rows':results,
             'question':{'selected':q['name'],'threshold':q['threshold'],'development':q['development'],'test':qmetrics},
             'latency':latency_results,'verification':{m:read(OUT/f'verification/{m}-export.json') for m in SOURCES}}
    write(OUT/'reports/summary.json',summary)
    write(ROOT/'ai/config/cv15-final-evidence.json',summary)


def master():
    if (OUT/'protocol.json').exists():
        raise FileExistsError('Experiment already initialized; resume individual stages explicitly')
    OUT.mkdir(parents=True,exist_ok=True)
    preserved={}
    for model in SOURCES:
        p=ROOT/'ai/artifacts'/SOURCES[model]/'reports/summary.json';preserved[str(p)]=sha(p)
        for seed in SEEDS: preserved[str(checkpoint(model,seed))]=sha(checkpoint(model,seed))
    write(OUT/'protocol.json',{'created_utc':datetime.now(timezone.utc).isoformat(),
         'manifest_sha256':sha(BASE/'sentences.jsonl'),'preserved_sha256':preserved,
         'train_signers':'existing 14 train signers','calibration_signers':['REAL06'],
         'development_selection_signers':['REAL08'],'test_signers':['REAL17','REAL18'],
         'model_seeds':list(SEEDS),'training_policy':'existing frozen CUDA checkpoints; only auxiliary models are fitted',
         'sampling':'source-normalized cache sampled to15fps then adjacent delta recomputed',
         'question_candidates':['logistic C=.001,.01,.1,1 class_weight=balanced','tree depth=2,3,4 min_leaf=20'],
         'question_selection':'max development positive F1, then min FPR, then prefer logistic',
         'calibration':'unweighted standardized logistic C=.1 for gloss correctness, C=1 for question score',
         'test_policy':'configuration hashes frozen after development, then evaluate test once; historical test previously observed',
         'physical_gpu':1,'latency':'batch1 FP32 independent3process per model/scope; no preceding same-request forward'})
    env={**os.environ,'PYTHONPATH':str(ROOT/'ai/src'),'CUDA_VISIBLE_DEVICES':'1','OMP_NUM_THREADS':'4',
         'MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'1'}
    def step(stage,model=None,seed=None,scope=None,index=None,gpu=False):
        key='-'.join(str(v) for v in (stage,model,seed,scope,index) if v is not None)
        write(OUT/'status.json',{'status':'running','stage':key,'updated_utc':datetime.now(timezone.utc).isoformat()})
        command=[str(ROOT/('ai/.venv-gpu/bin/python' if gpu else '.venv/bin/python')),'-u',str(Path(__file__)),stage]
        for flag,value in [('--model',model),('--seed',seed),('--scope',scope),('--index',index)]:
            if value is not None: command.extend([flag,str(value)])
        print('Starting',key,flush=True)
        log=OUT/f'logs/{key}.log';log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('w') as f:subprocess.run(command,env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
        write(OUT/f'done/{key}.json',{'command':command,'log_sha256':sha(log)})
    step('prepare');step('question')
    for model in SOURCES:
        for seed in SEEDS:step('val',model,seed,gpu=True);step('calibrate',model,seed)
    write(OUT/'frozen-test.json',{'protocol_sha256':sha(OUT/'protocol.json'),
                                'profiles':{p.name:sha(p) for p in (OUT/'profiles').glob('*.json')},
                                'question_sha256':sha(OUT/'question/model.json'),
                                'frozen_utc':datetime.now(timezone.utc).isoformat()})
    for model in SOURCES:
        for seed in SEEDS:step('test',model,seed,gpu=True)
        step('verify',model,gpu=True)
        for scope in ('gloss','cv_result'):
            for index in range(3):step('latency',model,scope=scope,index=index,gpu=True)
    for p,digest in preserved.items():
        if sha(p)!=digest:raise ValueError('Preserved experiment changed: '+p)
    step('summarize')
    write(OUT/'status.json',{'status':'completed','summary':str(OUT/'reports/summary.json')})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['master','prepare','question','val','test','calibrate','latency','verify','summarize'])
    p.add_argument('--model',choices=list(SOURCES));p.add_argument('--seed',type=int,default=42)
    p.add_argument('--scope',choices=['gloss','cv_result']);p.add_argument('--index',type=int,default=0);a=p.parse_args()
    if a.stage=='master':master()
    elif a.stage=='prepare':prepare()
    elif a.stage=='question':train_question()
    elif a.stage in ('val','test'):infer(a.model,a.seed,a.stage)
    elif a.stage=='calibrate':calibrate(a.model,a.seed)
    elif a.stage=='latency':latency(a.model,a.scope,a.index)
    elif a.stage=='verify':verify_export(a.model)
    elif a.stage=='summarize':summarize()
