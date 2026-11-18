"""Run the authorized 50-gloss BiLSTM experiment sequentially, with durable logs.

No raw data is modified/deleted; existing run/artifact paths are never overwritten.
Restarting skips completed steps and resumes an unfinished training epoch boundary.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'ai/src'))
from cv_pipeline.sequence import file_sha256,read_sentence_manifest
from cv_pipeline.sentence_runtime import write_json

OUTPUT=ROOT/'ai/artifacts/sentence-benchmark-v1'
MANIFEST=OUTPUT/'data/sentences.jsonl'
VOCAB=ROOT/'ai/config/sentence-new-friendly50-v1-labels.txt'
SEEDS=(42,123,2026)
ENV={**os.environ,'PYTHONPATH':str(ROOT/'ai/src'),'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'1'}


def stamp():return datetime.now(timezone.utc).isoformat()

def run_step(name,module,args):
    marker=OUTPUT/'protocol'/f'{name}.done.json'
    if marker.exists():return
    write_json(OUTPUT/'protocol/status.json',{'status':'running','step':name,'updated_utc':stamp()})
    log=OUTPUT/'reports'/f'{name}.log';log.parent.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,'-u','-m','cv_pipeline.'+module]+list(map(str,args))
    with log.open('a') as handle:
        handle.write('\n'+stamp()+' '+json.dumps(command)+'\n');handle.flush()
        result=subprocess.run(command,cwd=ROOT,env=ENV,stdout=handle,stderr=subprocess.STDOUT)
    if result.returncode:
        write_json(OUTPUT/'protocol/status.json',{'status':'failed','step':name,'returncode':result.returncode,'log':str(log),'updated_utc':stamp()})
        raise RuntimeError(f'{name} failed; inspect {log}')
    write_json(marker,{'status':'completed','command':command,'log_sha256':file_sha256(log),'finished_utc':stamp()})


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    contract=OUTPUT/'protocol/common-contract.json'
    if not contract.exists():
        write_json(contract,{'benchmark_contract':'sms-sentence-benchmark-v1','date':'2026-10-23',
            'model':'BiLSTM-CTC','architecture':{'input':465,'hidden':256,'layers':2,'bidirectional':True,'dropout':.3,'ctc_classes':51,'cpu_backend':'dense-directions-v1'},
            'vocabulary_bytes_sha256':file_sha256(VOCAB),'manifest_sha256':file_sha256(MANIFEST),
            'angles':['F'],'stage':'scratch','seeds':list(SEEDS),'device':'cpu','precision':'FP32',
            'optimizer':{'name':'AdamW','lr':.0003,'weight_decay':.0001,'batch_size':16,'epochs':60,'patience':10,'clipping':1},
            'selection':'multi val WER; then all val WER; then earlier epoch','decoder':'greedy','beam_width':10,
            'deployment_seed_policy':'seed 42 preselected; report all three quality seeds',
            'latency':{'threads':4,'interop_threads':1,'batch':1,'concurrency':1,'warmups':20,'repeats':100,'processes':3,'panel':'validation P50/P95, 20 unique per bucket'},
            'test_scope':'closed; no full-domain claim for source-pruned data','session_e2e':'not measured',
            'acceptance':'report research targets; deployment size/F1 gates unspecified; no invented service pass',
            'source_code_sha256':{p.name:file_sha256(p) for p in sorted((ROOT/'ai/src/cv_pipeline').glob('*.py'))}})
    # Feature production was explicitly started before this runner. Wait for all
    # train/val receipts; no access to test keypoint/feature content here.
    records=read_sentence_manifest(MANIFEST)
    expected=[MANIFEST.parent/r['features_path'] for r in records if r['split'] in ('train','val')]
    while not all(p.exists() and p.with_suffix('.meta.json').exists() for p in expected):
        write_json(OUTPUT/'protocol/status.json',{'status':'waiting_for_features','complete':sum(p.with_suffix('.meta.json').exists() for p in expected),'required':len(expected),'updated_utc':stamp()})
        time.sleep(15)
    # Ensure the separate real-data overfit diagnostic has reached its goal.
    diagnostic=OUTPUT/'runs/diagnostic-overfit20/history.json'
    while True:
        if diagnostic.exists():
            history=json.loads(diagnostic.read_text())
            if history and min(r['val_wer'] for r in history)<=.05:break
            if history and history[-1]['epoch']>=400:raise RuntimeError('diagnostic overfit did not meet WER <= .05')
        write_json(OUTPUT/'protocol/status.json',{'status':'waiting_for_overfit_gate','updated_utc':stamp()})
        time.sleep(15)
    for seed in SEEDS:
        run=OUTPUT/f'runs/bilstm/seed-{seed}'
        if not (OUTPUT/'protocol'/f'train-{seed}.done.json').exists():
            args=['--manifest',MANIFEST,'--vocabulary',VOCAB,'--output',run,'--model','bilstm','--hidden-size',256,'--num-layers',2,'--dropout',.3,
                  '--cpu-backend','dense-directions-v1','--cache-features','--epochs',60,'--batch-size',16,'--lr',.0003,'--weight-decay',.0001,'--early-stopping',10,'--seed',seed,'--device','cpu']
            if (run/'last.pt').exists():args+=['--resume',run/'last.pt']
            run_step(f'train-{seed}','train_sequence',args)
        run_step(f'val-{seed}','evaluate_sequence',['--manifest',MANIFEST,'--checkpoint',run/'best.pt','--split','val','--scope','closed','--decoder','greedy','--device','cpu','--output',OUTPUT/f'predictions/bilstm/seed-{seed}/val'])
        run_step(f'size-{seed}','benchmark_model_size',['--checkpoint',run/'best.pt','--output',OUTPUT/f'exports/bilstm/seed-{seed}'])
    panel=OUTPUT/'latency/latency_samples.json'
    if not panel.exists():run_step('latency-panel','benchmark_sentence_latency',['--manifest',MANIFEST,'--panel',panel,'--create-panel'])
    # Training has ended before latency begins. Each call is a fresh process.
    for process_index in range(3):
        for seed in SEEDS:
            run_step(f'latency-{seed}-process-{process_index}','benchmark_sentence_latency',[
                '--manifest',MANIFEST,'--checkpoint',OUTPUT/f'runs/bilstm/seed-{seed}/best.pt',
                '--panel',panel,'--process-index',process_index,'--device','cpu','--threads',4,
                '--output',OUTPUT/f'latency/seed-{seed}/process-{process_index}'])
    for seed in SEEDS:
        run_step(f'freeze-{seed}','freeze_sequence_protocol',['--manifest',MANIFEST,'--checkpoint',OUTPUT/f'runs/bilstm/seed-{seed}/best.pt',
            '--validation-report',OUTPUT/f'predictions/bilstm/seed-{seed}/val/metrics.json','--scope','closed','--output',OUTPUT/f'protocol/seed-{seed}-frozen.json'])
    campaign=OUTPUT/'protocol/frozen-campaign.json'
    if not campaign.exists():
        write_json(campaign,{'frozen':True,'frozen_at_utc':stamp(),'contract_sha256':file_sha256(contract),'panel_sha256':file_sha256(panel),
            'candidates':[{'seed':s,'checkpoint_sha256':file_sha256(OUTPUT/f'runs/bilstm/seed-{s}/best.pt'),
                           'validation_sha256':file_sha256(OUTPUT/f'predictions/bilstm/seed-{s}/val/metrics.json'),
                           'export_sha256':file_sha256(OUTPUT/f'exports/bilstm/seed-{s}/model-scripted.pt')} for s in SEEDS]})
    preparation = OUTPUT/'data/test-feature-preparation.jsonl'
    input_rejections = OUTPUT/'protocol/test-input-rejections.json'
    run_step('test-features','build_sentence_features',['--manifest',preparation if preparation.exists() else MANIFEST,'--splits','test','--resume'])
    for seed in SEEDS:
        run_step(f'test-{seed}','evaluate_sequence',['--manifest',MANIFEST,'--checkpoint',OUTPUT/f'runs/bilstm/seed-{seed}/best.pt',
            '--split','test','--scope','closed','--decoder','greedy','--device','cpu','--protocol',OUTPUT/f'protocol/seed-{seed}-frozen-input-qa.json' if input_rejections.exists() else OUTPUT/f'protocol/seed-{seed}-frozen.json',
            '--output',OUTPUT/f'predictions/bilstm/seed-{seed}/test']+(['--input-rejections',input_rejections] if input_rejections.exists() else []))
        run_step(f'deployment-quality-{seed}','verify_sentence_deployment',['--manifest',MANIFEST,
            '--package',OUTPUT/f'exports/bilstm/seed-{seed}','--predictions-root',OUTPUT/f'predictions/bilstm/seed-{seed}',
            '--output',OUTPUT/f'metrics/deployment-seed-{seed}.json'])
    run_step('summary','report_sentence_benchmark',['--root',OUTPUT,'--report',ROOT/'BiLSTM_training_benchmark.md'])
    write_json(OUTPUT/'protocol/status.json',{'status':'completed_with_input_failure' if input_rejections.exists() else 'completed',
        'updated_utc':stamp(),'report':str(ROOT/'BiLSTM_training_benchmark.md'),
        'input_rejections':len(json.loads(input_rejections.read_text())['rejections']) if input_rejections.exists() else 0})

if __name__=='__main__':main()
