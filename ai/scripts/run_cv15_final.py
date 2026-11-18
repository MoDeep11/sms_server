"""Complete the15fps campaign after development-only timebase diagnosis.

Native15 and15-input/restored30-model results remain separate. No original
gloss weights are trained or modified. Test scores never select configuration.
"""
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'ai/artifacts/cv15-final-v1'
OUT=ROOT/'ai/artifacts/cv15-final-v2'
os.environ['SMS_CV15_OUTPUT']=str(OUT)
os.environ['SMS_CV15_ADAPTATION']='restore30'
os.environ['SMS_CV15_QUESTION_FEATURE']='canonical74-relative-face-pool3-v2'
os.environ['SMS_CV15_EXTERNAL_SUPERVISOR']='1'
import run_cv15_campaign as c
import json,shutil,subprocess,statistics
import numpy as np


def main():
    global BASE,OUT
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-openpose15',type=Path,default=BASE)
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    BASE,OUT=args.source_openpose15.resolve(),args.output.resolve()
    c.OUT=OUT
    os.environ['SMS_CV15_OUTPUT']=str(OUT)
    if (OUT/'protocol.json').exists():raise FileExistsError('Use a new experiment version')
    (OUT/'data').mkdir(parents=True,exist_ok=True)
    for name in ['manifest.jsonl','features','preparation.json','face-summary.npz']:
        (OUT/'data'/name).symlink_to(BASE/'data'/name,target_is_directory=name=='features')
    from cv_pipeline.cv_result import relative_face_summary
    with np.load(BASE/'data/face-summary.npz',allow_pickle=False) as z:
        vectors=np.stack([relative_face_summary(x) for x in z['values']]);valid=z['valid']
    np.savez_compressed(OUT/'data/face-summary-relative.npz',values=vectors,valid=valid)
    old=c.read(BASE/'protocol.json')
    c.write(OUT/'protocol.json',{**old,'development_revision':{
        'reason':'REAL08 native15 development WER increased; observed native test prediction files were not inspected for selection',
        'source_experiment':str(BASE.relative_to(ROOT)),
        'model_input':'15fps observations interpolated to training30fps clock; recompute delta/local/geometry',
        'question_extension':'relative changes between three temporal face pools; no IDs/gloss/duration inputs',
        'question_selection':'compare relative-face candidates and previous absolute-face baseline by REAL08 F1/FPR only',
        'test_policy':'historical held-out signers; not a new untouched dataset; freeze selected profiles before this test pass'},
        'auxiliary_fits_only':True})
    env={**os.environ,'PYTHONPATH':str(ROOT/'ai/src'),'CUDA_VISIBLE_DEVICES':'1',
         'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'1'}
    def step(stage,model=None,seed=None,scope=None,index=None,native=False,gpu=False):
        key='-'.join(str(v) for v in (('native-'+stage if native else stage),model,seed,scope,index) if v is not None)
        c.write(OUT/'status.json',{'status':'running','stage':key})
        target=OUT/'native15' if native else OUT
        child_env={**env,'SMS_CV15_OUTPUT':str(target),'SMS_CV15_ADAPTATION':'native15' if native else 'restore30'}
        command=[str(ROOT/('ai/.venv-gpu/bin/python' if gpu else '.venv/bin/python')),'-u',str(ROOT/'ai/scripts/run_cv15_campaign.py'),stage]
        for flag,value in [('--model',model),('--seed',seed),('--scope',scope),('--index',index)]:
            if value is not None:command += [flag,str(value)]
        print('Starting',key,flush=True)
        log=OUT/f'logs/{key}.log';log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('w') as f:subprocess.run(command,cwd=ROOT,env=child_env,stdout=f,stderr=subprocess.STDOUT,check=True)
        c.write(OUT/f'done/{key}.json',{'command':command,'log_sha256':c.sha(log)})
    step('question')
    relative=c.read(OUT/'question/model.json');absolute=c.read(BASE/'question/model.json')
    def rank(q):return (q['development']['f1'],-q['development']['false_positive_rate'])
    selected=relative if rank(relative)>rank(absolute) else absolute
    c.write(OUT/'question/feature-comparison.json',{
        'absolute':{'name':absolute['name'],'feature_version':absolute['feature_version'],'development':absolute['development']},
        'relative':{'name':relative['name'],'feature_version':relative['feature_version'],'development':relative['development']},
        'selected_feature_version':selected['feature_version']})
    c.write(OUT/'question/model.json',selected)
    for model in c.SOURCES:
        for seed in c.SEEDS:step('val',model,seed,gpu=True);step('calibrate',model,seed)
    from cv_pipeline.sentence_metrics import aligned_quality
    from cv_pipeline.sequence import read_gloss_vocabulary
    vocab,_=read_gloss_vocabulary(ROOT/'ai/config/sentence-new-friendly50-v1-labels.txt')
    candidates=[]
    for model in c.SOURCES:
        native=[];restored=[]
        for seed in c.SEEDS:
            for source,collection in [(BASE,native),(OUT,restored)]:
                rows=[r for r in map(json.loads,(source/f'predictions/{model}/seed-{seed}/val.jsonl').read_text().splitlines())
                      if r['signer_id']=='REAL08' and len(r['glosses'])>1]
                collection.append(aligned_quality([r['glosses'] for r in rows],[r['predicted_glosses'] for r in rows],list(vocab)))
        candidates.append({'model':model,'native_mean_wer':statistics.mean(r['wer'] for r in native),
                           'mean_multi_wer':statistics.mean(r['wer'] for r in restored),
                           'mean_multi_f1':statistics.mean(r['aligned_token_macro_f1_ref_supported'] for r in restored)})
    chosen=min(candidates,key=lambda x:(x['mean_multi_wer'],-x['mean_multi_f1'],x['model']))
    if chosen['mean_multi_wer']>=min(x['native_mean_wer'] for x in candidates):
        raise ValueError('Restoration did not improve development; inspect before any test')
    c.write(OUT/'selection.json',{'default_model':chosen['model'],'input_adaptation':'restore30','candidates':candidates,
                                'policy':'REAL08 mean3seeds multi WER then F1; native15 reported separately'})
    for path in (OUT/'profiles').glob('*.json'):
        value=c.read(path);value['default_model']=chosen['model'];value['selection_sha256']=c.sha(OUT/'selection.json')
        c.write(path,value)
    c.write(OUT/'frozen-test.json',{'protocol_sha256':c.sha(OUT/'protocol.json'),
                                  'profiles':{p.name:c.sha(p) for p in (OUT/'profiles').glob('*.json')},
                                  'question_sha256':c.sha(OUT/'question/model.json'),
                                  'selection_sha256':c.sha(OUT/'selection.json')})
    native_root=OUT/'native15';native_root.mkdir()
    (native_root/'data').symlink_to(BASE/'data',target_is_directory=True)
    shutil.copytree(BASE/'profiles',native_root/'profiles');shutil.copytree(BASE/'question',native_root/'question')
    c.write(native_root/'frozen-test.json',{'profiles':{p.name:c.sha(p) for p in (native_root/'profiles').glob('*.json')},
                                         'question_sha256':c.sha(native_root/'question/model.json')})
    for model in c.SOURCES:
        for seed in c.SEEDS:
            step('test',model,seed,native=True,gpu=True)
            step('test',model,seed,gpu=True)
        step('verify',model,gpu=True)
        for index in range(3):step('latency',model,scope='gloss',index=index,native=True,gpu=True)
        for scope in ('gloss','cv_result'):
            for index in range(3):step('latency',model,scope=scope,index=index,gpu=True)
    step('summarize')
    summary=c.read(OUT/'reports/summary.json');summary['selection']=c.read(OUT/'selection.json')
    summary['question']['feature_comparison']=c.read(OUT/'question/feature-comparison.json')
    for row in summary['rows']:
        p=native_root/f"predictions/{row['model']}/seed-{row['seed']}/test.jsonl"
        rows=list(map(json.loads,p.read_text().splitlines()));row['native15_quality']={}
        for scope,selected_rows in [('all',rows),('multi',[r for r in rows if len(r['glosses'])>1]),('single',[r for r in rows if len(r['glosses'])==1])]:
            score=aligned_quality([r['glosses'] for r in selected_rows],[r['predicted_glosses'] for r in selected_rows],list(vocab))
            row['native15_quality'][scope]={k:score[k] for k in ['sentences','wer','sentence_exact_match','aligned_token_macro_f1_ref_supported','substitutions','deletions','insertions']}
    for model in c.SOURCES:
        ls=[c.read(native_root/f'latency/{model}/gloss/process-{i}/latency.json') for i in range(3)]
        summary['latency'][model]['native15_gloss']={k:{'process_values':[v['actual_val'][k] for v in ls],
                                                      'process_median':statistics.median(v['actual_val'][k] for v in ls)} for k in ('p50_ms','p95_ms')}
    for path,digest in summary['protocol']['preserved_sha256'].items():
        if c.sha(path)!=digest:raise ValueError('Original experiment changed')
    c.write(OUT/'reports/summary.json',summary);c.write(ROOT/'ai/config/cv15-final-evidence.json',summary)
    c.write(OUT/'status.json',{'status':'completed','default_model':summary['selection']['default_model']})
    print('Final15fps campaign complete',flush=True)


if __name__=='__main__':main()
