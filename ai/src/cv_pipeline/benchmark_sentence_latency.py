"""Batch-one eager FP32 latency, separated timers, raw requests and process reports."""
from __future__ import annotations
import argparse
import json
import os
import resource
import time
from pathlib import Path
import numpy as np
import torch
from .sequence import file_sha256,feature_path_for,feature_receipt,read_sentence_manifest,decode_glosses
from .sentence_runtime import load_sentence_checkpoint,resolve_device,environment,write_json


def timed_ms(function,device,synchronize=None,clock=time.perf_counter_ns):
    sync=synchronize or torch.cuda.synchronize
    if device.type=='cuda':sync(device)
    started=clock();result=function()
    if device.type=='cuda':sync(device)
    return result,(clock()-started)/1_000_000


def distribution(values):
    if not values:return {'status':'not_measured','count':0}
    a=np.asarray(values,float)
    return {'status':'completed','count':len(a),'p50_ms':float(np.percentile(a,50,method='linear')),
            'p95_ms':float(np.percentile(a,95,method='linear')),'mean_ms':float(a.mean()),
            'std_ms':float(a.std(ddof=1)) if len(a)>1 else None,'max_ms':float(a.max())}


def create_panel(manifest:Path,output:Path):
    if output.exists():raise FileExistsError(output)
    records=[r for r in read_sentence_manifest(manifest) if r['split']=='val' and r['in_vocabulary']]
    lengths=[feature_receipt(manifest,r)['frames'] for r in records]
    boundaries=np.percentile(lengths,[50,95],method='linear').tolist()
    rows=[]
    for r,length in zip(records,lengths):
        receipt=feature_receipt(manifest,r)
        rows.append({'sample_id':r['sample_id'],'features_path':str(feature_path_for(manifest,r).resolve()),
                     'feature_sha256':receipt['feature_sha256'],'T':length,'duration_sec':r['duration_sec'],
                     'bucket':'short' if length<=boundaries[0] else 'medium' if length<=boundaries[1] else 'long'})
    balanced=[]
    for name in ('short','medium','long'):
        group=sorted([r for r in rows if r['bucket']==name],key=lambda r:(r['T'],r['sample_id']))
        positions=np.linspace(0,len(group)-1,min(20,len(group))).round().astype(int) if group else []
        balanced.extend(group[i] for i in positions)
    write_json(output,{'manifest_sha256':file_sha256(manifest),'source_split':'val','boundary_method':'linear-P50/P95',
                       'boundaries':boundaries,'population':rows,'balanced_panel':balanced,
                       'policy':'20 unique examples per bucket when available; 20 warmups and 100 trials per bucket per scope; all val examples once as actual distribution'})


def rss_mib():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):return int(line.split()[1])/1024
    return None


def measure_requests(entries,scopes,forward,recognize,device,prepare,warmups,repeats,process_index,panel_name):
    rows=[]
    for bucket in ('short','medium','long'):
        group=[r for r in entries if r['bucket']==bucket]
        if not group:continue
        prepared=[(r,prepare(r)) for r in group]
        for scope in scopes:
            for repeat in range(warmups+repeats):
                record,inputs=prepared[repeat%len(prepared)]
                function=(lambda:forward(inputs)) if scope=='model_only_ms' else (lambda:recognize(inputs))
                _,elapsed=timed_ms(function,device)
                if repeat>=warmups:
                    rows.append({'sample_id':record['sample_id'],'T':record['T'],'Tout':record['T'],
                                 'repeat_id':repeat-warmups,'process_id':process_index,'bucket':bucket,
                                 'panel':panel_name,'scope':scope,'latency_ms':elapsed,'status':'completed'})
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--checkpoint',type=Path)
    p.add_argument('--panel',type=Path,required=True);p.add_argument('--create-panel',action='store_true')
    p.add_argument('--output',type=Path);p.add_argument('--process-index',type=int,default=0)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--warmups',type=int,default=20);p.add_argument('--repeats',type=int,default=100)
    a=p.parse_args()
    if a.create_panel:create_panel(a.manifest,a.panel);return
    if not a.checkpoint or not a.output:p.error('checkpoint and output required for measurement')
    if min(a.threads,a.repeats)<1 or a.warmups<0:p.error('invalid threads/repeats')
    if a.output.exists() and any(a.output.iterdir()):raise FileExistsError(a.output)
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    device=resolve_device(a.device)
    panel=json.loads(a.panel.read_text())
    if panel['manifest_sha256']!=file_sha256(a.manifest):raise ValueError('panel/manifest mismatch')
    # Host inputs are prepared before cold-start; the timer begins at model load.
    def load_host(record):
        path=Path(record['features_path'])
        if file_sha256(path)!=record['feature_sha256']:raise ValueError('latency feature hash differs')
        with np.load(path,allow_pickle=False) as npz:values=npz['features']
        host=torch.from_numpy(values[:record['T']].copy()).unsqueeze(0)
        mask=torch.ones(1,record['T'],dtype=torch.bool);lengths=torch.tensor([record['T']])
        return host,mask,lengths
    first=load_host(panel['balanced_panel'][0]);baseline=rss_mib();started=time.perf_counter_ns()
    model,checkpoint=load_sentence_checkpoint(a.checkpoint,device)
    id_to_gloss={i:g for g,i in checkpoint['gloss_to_id'].items()}
    def recognize_host(inputs):
        host,mask,lengths=inputs[:3]
        logits=model(host.to(device),mask.to(device))
        return decode_glosses(logits,lengths,id_to_gloss)
    with torch.inference_mode():recognize_host(first)
    if device.type=='cuda':torch.cuda.synchronize(device)
    cold=(time.perf_counter_ns()-started)/1_000_000
    loaded=rss_mib()
    def prepare(record):
        host,mask,lengths=load_host(record)
        return host,mask,lengths,host.to(device),mask.to(device)
    def forward(inputs):return model(inputs[3],inputs[4]),inputs[2]
    with torch.inference_mode():
        raw=measure_requests(panel['balanced_panel'],('model_only_ms','recognition_ms'),forward,recognize_host,
                             device,prepare,a.warmups,a.repeats,a.process_index,'balanced_panel')
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        # Same actual validation distribution, one observation per input/scope.
        for record in panel['population']:
            inputs=prepare(record)
            for scope in ('model_only_ms','recognition_ms'):
                fn=(lambda:forward(inputs)) if scope=='model_only_ms' else (lambda:recognize_host(inputs))
                _,elapsed=timed_ms(fn,device)
                raw.append({'sample_id':record['sample_id'],'T':record['T'],'Tout':record['T'],
                            'repeat_id':0,'process_id':a.process_index,'bucket':record['bucket'],
                            'panel':'actual_val_distribution','scope':scope,'latency_ms':elapsed,'status':'completed'})
    groups={}
    for panel_name in ('balanced_panel','actual_val_distribution'):
        groups[panel_name]={}
        for scope in ('model_only_ms','recognition_ms'):
            selected=[r for r in raw if r['panel']==panel_name and r['scope']==scope]
            groups[panel_name][scope]={'all':distribution([r['latency_ms'] for r in selected])}
            for bucket in ('short','medium','long'):
                subset=[r for r in selected if r['bucket']==bucket]
                groups[panel_name][scope][bucket]={**distribution([r['latency_ms'] for r in subset]),
                    'unique_samples':len({r['sample_id'] for r in subset}),
                    'T_p50':float(np.percentile([r['T'] for r in subset],50)) if subset else None,
                    'T_max':max((r['T'] for r in subset),default=None)}
    a.output.mkdir(parents=True,exist_ok=True)
    raw_path=a.output/'trials.jsonl';raw_path.write_text(''.join(json.dumps(r)+'\n' for r in raw))
    write_json(a.output/'latency.json',{
        'status':'completed','checkpoint_sha256':file_sha256(a.checkpoint),'panel_sha256':file_sha256(a.panel),
        'process_index':a.process_index,'runtime':'eager','precision':'FP32','device':str(device),
        'batch_size':1,'concurrency':1,'cpu_threads':torch.get_num_threads(),'interop_threads':torch.get_num_interop_threads(),
        'warmups_per_bucket_per_scope':a.warmups,'trials_per_bucket_per_scope':a.repeats,
        'cold_start_ms':cold,'os_page_cache':'uncontrolled; may be warm','session_e2e_ms':None,
        'session_reason':'no service termination event or original-video timing instrumentation',
        'memory':{'baseline_rss_mib':baseline,'after_load_and_first_request_rss_mib':loaded,
                  'process_high_water_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  'cuda_peak_allocated_mib':torch.cuda.max_memory_allocated(device)/1024**2 if device.type=='cuda' else None},
        'groups':groups,'raw_trials_sha256':file_sha256(raw_path),'errors':0,'environment':environment()})

if __name__=='__main__':main()
