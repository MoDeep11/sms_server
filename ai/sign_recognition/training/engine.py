"""Train and benchmark native 15 fps CTC and emergency-word models."""
import collections
import hashlib
import itertools
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score

from cv_pipeline.sequence import file_sha256 as digest
from cv_pipeline.sentence_runtime import write_json as save
from .data import Samples, collate
from .mlflow_tracking import TrainingTracker, data_params
from ..models.recognizer import Recognizer

from cv_pipeline.sequence import edit_alignment, sequence_metrics
from cv_pipeline.sentence_runtime import LengthBucketBatchSampler, capture_rng, restore_rng, environment
from cv_pipeline.sentence_metrics import aligned_quality
from cv_pipeline.train_sequence import ctc_loss, seed_everything
from cv_pipeline.cv_result import ctc_scores

CAMPAIGN = Path(".")
BATCH_SIZE = 8
WORD_LOSS_WEIGHT = .3


def loader(rows, vocabulary, seed, epoch=0, training=False, device='cuda', batch_size=BATCH_SIZE):
    dataset=Samples(rows,vocabulary)
    if not training:
        return DataLoader(dataset,batch_size=batch_size,collate_fn=collate)
    sampler=LengthBucketBatchSampler([r['frames'] for r in rows],batch_size,seed)
    sampler.epoch=epoch
    return DataLoader(dataset,batch_sampler=sampler,collate_fn=collate,num_workers=2 if device=='cuda' else 0,
                      pin_memory=device=='cuda')


def forward(model,batch,device,task=None):
    return model(batch['features'].to(device),batch['frame_mask'].to(device),batch['quality'].to(device),task)


def loss_for(model, output, batch, device, task=None):
    logits, unknown, question = output
    if (model.task if task is None else task)=='word':
        return F.cross_entropy(logits,batch['targets'].to(device)-1)
    loss=ctc_loss(logits,batch,device).mean()
    for scores,targets in ((unknown,batch['unknown']),(question,batch['questions'])):
        if scores is None:
            continue
        labels=targets.to(device)
        known=labels>=0
        if known.any():
            selected=labels[known]
            positives=selected.sum()
            pos_weight=((selected.numel()-positives)/positives.clamp_min(1)).clamp(1,20)
            loss=loss+.2*F.binary_cross_entropy_with_logits(scores[known],selected,pos_weight=pos_weight)
    return loss


def decode(logits, ids):
    selected = logits.argmax(-1).tolist()
    return [ids[idx] for idx,group in itertools.groupby(selected) if idx]


@torch.inference_mode()
def predict(model, rows, vocabulary, device, *, details=False, timed=False, task=None):
    task = model.task if task is None else task
    ids={v:k for k,v in vocabulary.items()}
    results=[]
    model.eval()
    batches=loader(rows,vocabulary,0,batch_size=1 if timed else BATCH_SIZE)
    if timed and rows:
        warm=next(iter(batches))
        for _ in range(5):
            forward(model,warm,device,task)
        if device=='cuda':
            torch.cuda.synchronize()
    for batch in batches:
        begin=time.perf_counter()
        logits, unknown, question=forward(model,batch,device,task)
        logits=logits.cpu()
        for i,ref in enumerate(batch['glosses']):
            n=int(batch['input_lengths'][i])
            if task=='word':
                p=logits[i].softmax(-1)
                label=int(p.argmax())+1
                predicted=[ids[label]]
            else:
                predicted=decode(logits[i,:n],ids)
            result={'sample_id':batch['sample_ids'][i], 'signer':batch['signer_ids'][i],
                    'angle':batch['angles'][i], 'ref':ref,'hyp':predicted}
            if timed:
                result['latency_ms']=(time.perf_counter()-begin)*1000
            if details:
                if task=='word':
                    result['sentence_raw']=float(p.max())
                    result['sentence_features']=[float(torch.logit(p.max().clamp(1e-6,1-1e-6)))]
                else:
                    score=ctc_scores(logits[i,:n],ids,float((batch['features'][i,:n,296:370]>.5).any(-1).float().mean()))
                    result['sentence_raw']=score['raw_score']
                    result['sentence_features']=score['sequence_features']
                    alignment=[op=='correct' for op,_,hyp in edit_alignment(ref,predicted) if hyp is not None]
                    result['tokens']=[{'raw':v['raw_score'],'features':v['score_features'],'correct':int(correct)}
                                      for v,correct in zip(score['tokens'],alignment)]
                    if unknown is not None:
                        labels=batch['unknown'][i,:n]
                        valid=labels>=0
                        pred=unknown[i,:n].detach().cpu()[valid]>=0
                        true=labels[valid]>0
                        result['weak_unknown_counts']=[int((pred & true).sum()),int((pred & ~true).sum()),
                                                       int((~pred & true).sum()),int(valid.sum())]
                    if question is not None and batch['questions'][i]>=0:
                        result['question_logit']=float(question[i])
                        result['question_target']=int(batch['questions'][i])
            results.append(result)
    return results


def calibration_items(rows, kind):
    if kind=='token':
        return [token for row in rows for token in row.get('tokens',[])]
    if kind=='question':
        return [{'features':[r['question_logit']], 'raw':1/(1+np.exp(-np.clip(r['question_logit'],-50,50))),
                 'correct':r['question_target']} for r in rows if 'question_target' in r]
    return [{'features':r['sentence_features'],'raw':r['sentence_raw'],'correct':int(r['ref']==r['hyp'])}
            for r in rows if 'sentence_features' in r]


def fit_profile(calibration, selection, kind):
    train=calibration_items(calibration,kind)
    select=calibration_items(selection,kind)
    if not train or len({r['correct'] for r in train})<2:
        return {'status':'insufficient_class_support','samples':len(train)}
    x=np.asarray([r['features'] for r in train])
    center=x.mean(0)
    scale=x.std(0).clip(1e-6)
    fit=LogisticRegression(max_iter=500,C=.1).fit((x-center)/scale,[r['correct'] for r in train])
    profile={'status':'fitted_REAL06','samples':len(train),'center':center.tolist(),'scale':scale.tolist(),
             'coef':fit.coef_[0].tolist(),'intercept':float(fit.intercept_[0])}
    if select:
        values=calibrated(select,profile)
        y=np.asarray([r['correct'] for r in select])
        if kind=='question':
            options=np.linspace(.05,.95,19)
            profile['threshold']=float(max(options,key=lambda t:(f1_score(y,values>=t,zero_division=0),t)))
        else:
            candidates=[float(t) for t in np.linspace(0,1,101)
                        if (values>=t).sum()>=20 and y[values>=t].mean()>=.9]
            profile['threshold']=min(candidates) if candidates else None
        profile['selection_samples']=len(select)
    return profile


def calibrated(items,profile):
    x=np.asarray([r['features'] for r in items])
    z=((x-profile['center'])/profile['scale'])@np.asarray(profile['coef'])+profile['intercept']
    return 1/(1+np.exp(-np.clip(z,-50,50)))


def probability_metrics(values,target,threshold):
    p=np.clip(np.asarray(values),1e-7,1-1e-7)
    y=np.asarray(target)
    bins=np.minimum((p*10).astype(int),9)
    ece=sum(abs(p[bins==i].mean()-y[bins==i].mean())*(bins==i).mean()
            for i in range(10) if (bins==i).any())
    result={'n':len(p),'positives':int(y.sum()),'brier':float(np.mean((p-y)**2)),
            'ece10':float(ece),'nll':float(np.mean(-y*np.log(p)-(1-y)*np.log(1-p)))}
    if threshold is not None:
        accepted=p>=threshold
        result.update(coverage=float(accepted.mean()),precision=float(y[accepted].mean()) if accepted.any() else None,
                      recall=float(y[accepted].sum()/y.sum()) if y.sum() else None,
                      f1=float(f1_score(y,accepted,zero_division=0)),
                      false_positive_rate=float(accepted[y==0].mean()) if (y==0).any() else None)
    return result


def summarize(rows,vocabulary,profiles,task):
    if not rows:
        return {'status':'no_evaluable_samples','n':0}
    references=[r['ref'] for r in rows]
    hypotheses=[r['hyp'] for r in rows]
    result={'n':len(rows),'oov':sum(not set(r['ref'])<=vocabulary.keys() for r in rows)}
    if task=='word':
        y=[r[0] for r in references]
        pred=[r[0] if r else '' for r in hypotheses]
        result.update(accuracy=float(np.mean(np.asarray(y)==pred)),
                      macro_f1=float(f1_score(y,pred,labels=sorted(set(y)),average='macro',zero_division=0)))
    else:
        for name, group in (('all',rows),('multi',[r for r in rows if len(r['ref'])>=2])):
            if not group:
                continue
            scores=aligned_quality([r['ref'] for r in group],[r['hyp'] for r in group],list(vocabulary))
            result[name]={k:scores[k] for k in ('sentences','wer','sentence_exact_match','substitutions','deletions','insertions',
                                                'aligned_token_macro_f1_ref_supported','reference_tokens')}
    result['per_signer_angle']={}
    for signer,angle in sorted({(r['signer'],r['angle']) for r in rows}):
        group=[r for r in rows if r['signer']==signer and r['angle']==angle]
        result['per_signer_angle'][f'{signer}/{angle}']=sequence_metrics([r['ref'] for r in group],[r['hyp'] for r in group])
    times=[r['latency_ms'] for r in rows if 'latency_ms' in r]
    if times:
        result['batch1_ms']={'p50':float(np.percentile(times,50)),'p95':float(np.percentile(times,95)),'samples':len(times)}
    for kind,profile in profiles.items():
        items=calibration_items(rows,kind)
        if not items:
            continue
        target=[r['correct'] for r in items]
        report={'raw':probability_metrics([r['raw'] for r in items],target,.5 if kind=='question' else None),
                'calibration_status':profile['status']}
        if profile['status']=='fitted_REAL06':
            p=calibrated(items,profile)
            report['calibrated']=probability_metrics(p,target,profile.get('threshold'))
            if kind=='question' and any(target):
                report['calibrated']['average_precision']=float(average_precision_score(target,p))
            if kind!='question':
                order=np.argsort(-p,kind='stable')
                truth=np.asarray(target)[order]
                report['coverage_risk']=[
                    {'coverage':n/len(truth),'risk':1-float(truth[:n].mean())}
                    for n in sorted({max(1,round(len(truth)*f)) for f in (.1,.25,.5,.75,1.)})
                ]
        if kind=='question':
            report['coverage']=len(items)/len(rows)
        result[kind]=report
    unknown=[r['weak_unknown_counts'] for r in rows if 'weak_unknown_counts' in r]
    if unknown:
        tp,fp,fn,n=map(int,np.asarray(unknown).sum(0))
        result['weak_gap_agreement']={'frames':n,'positive':tp+fn,'precision':tp/max(tp+fp,1),
                                     'recall':tp/max(tp+fn,1),'f1':2*tp/max(2*tp+fp+fn,1)}
    return result


def save_torch(path, contents):
    pending=path.with_suffix('.partial')
    torch.save(contents,pending)
    pending.replace(path)


def epoch_rows_for(rows, mixture, epoch):
    if mixture != 'paired':
        return rows
    # Each ID is seen once per epoch, with source assignment rotated across epochs.
    return [r.get('alternate',r) if (index+epoch)%2==0 else r for index,r in enumerate(rows)]


def run_training(config, train, validation, evaluation, vocabulary, device, word_data=None,
                 *, training_cutoff=None):
    # Optional MLflow tracking (MLFLOW_TRACKING_ENABLED); a disabled tracker is a no-op and
    # tracker errors never propagate. Only training errors reach the except branch.
    tracker=TrainingTracker.from_env()
    try:
        return _run_training(config,train,validation,evaluation,vocabulary,device,word_data,
                             training_cutoff=training_cutoff,tracker=tracker)
    except BaseException as exc:
        tracker.fail(exc)
        raise


def _run_training(config, train, validation, evaluation, vocabulary, device, word_data=None,
                  *, training_cutoff=None, tracker):
    directory=CAMPAIGN/'models'/config['id']
    directory.mkdir(parents=True,exist_ok=True)
    ready=directory/'result.json'
    best=directory/'best.pt'
    last=directory/'last.pt'
    identity=hashlib.sha256(json.dumps({'config':config,'train':train,'validation':validation,
                                       'evaluation':evaluation,'vocabulary':vocabulary,'word_data':word_data},sort_keys=True,
                                      ensure_ascii=False).encode()).hexdigest()
    if ready.exists():
        result=json.loads(ready.read_text())
        if result['identity']!=identity or digest(best)!=result['checkpoint_sha256']:
            raise ValueError(f'Completed run differs from frozen experiment: {config["id"]}')
        if tracker.enabled and (directory/'config.json').exists():
            # Idempotent: backfills epochs/final results missed during an MLflow outage.
            tracker.start(json.loads((directory/'config.json').read_text()),artifact_dir=directory,
                          extra_params=data_params(train,evaluation),tags={'sms.device':device})
            tracker.log_final(result,directory)
        return result
    seed=config['seed']
    seed_everything(seed)
    word_vocabulary = word_data['vocabulary'] if word_data else {}
    model=Recognizer(config['architecture'],len(vocabulary),config['task'],config['ablation'],len(word_vocabulary),model_args=config.get('model_args')).to(device)
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=config.get('lr',3e-4),weight_decay=config.get('weight_decay',1e-4))
    history=[]
    best_rank=(float('inf'),float('inf'))
    best_epoch=0
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=False)
        if state['identity']!=identity:
            raise ValueError(f'Resume inputs changed: {config["id"]}')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        history,best_rank,best_epoch=state['history'],tuple(state['best_rank']),state['best_epoch']
        restore_rng(state['rng'])
    run_config={'identity':identity,'configuration':config,'vocabulary':vocabulary,
                'model_args':model.recognizer.model_args,'environment':environment(),
                'train_count':len(train),'selection_count':len(validation),
                'word_train_count':len(word_data['train']) if word_data else 0,
                'word_vocabulary':word_vocabulary}
    save(directory/'config.json',run_config)
    if tracker.enabled:
        group=optimizer.param_groups[0]
        tracker.start(run_config,artifact_dir=directory,tags={'sms.device':device},
                      extra_params={'device':device,'optimizer':type(optimizer).__name__,
                                    'optimizer.lr':group['lr'],'optimizer.weight_decay':group['weight_decay'],
                                    'train.batch_size':BATCH_SIZE,'train.gradient_clip':5.,
                                    'train.word_loss_weight':WORD_LOSS_WEIGHT if word_data else None,
                                    **data_params(train,evaluation)})
        tracker.log_epochs(history)  # resumed epochs not yet on the server (no-op otherwise)
    for epoch in range(len(history)+1,config['epochs']+1):
        if history and len(history)-best_epoch>=config['patience']:
            break
        if training_cutoff is not None and history:
            estimate = statistics.median(item['wall_sec'] for item in history[-3:])
            if time.time() + estimate > training_cutoff:
                break
        start=time.monotonic()
        model.train()
        total_loss=0.
        exposure=collections.Counter()
        if device=='cuda':
            torch.cuda.reset_peak_memory_stats()
        epoch_rows=epoch_rows_for(train,config['mixture'],epoch)
        batches=loader(epoch_rows,vocabulary,seed,epoch,training=True,device=device)
        word_batches=None
        word_batch_count=0
        word_loss_total=0.
        word_exposure=collections.Counter()
        if word_data:
            word_rows=epoch_rows_for(word_data['train'],config['mixture'],epoch)
            word_batches=loader(word_rows,word_vocabulary,seed+1,epoch,training=True,device=device)
            word_batch_count=len(word_batches)
            word_batches=iter(word_batches)
        epoch_timed_out = False
        for index,batch in enumerate(batches):
            if training_cutoff is not None and index % 8 == 0 and time.time() >= training_cutoff:
                epoch_timed_out = True
                break
            optimizer.zero_grad(set_to_none=True)
            loss=loss_for(model,forward(model,batch,device),batch,device)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss in {config["id"]}')
            loss.backward()
            total_loss+=float(loss.detach())*len(batch['sample_ids'])
            exposure.update(batch['source_counts'])
            word_steps=(index+1)*word_batch_count//len(batches)-index*word_batch_count//len(batches)
            for _ in range(word_steps):
                words=next(word_batches)
                word_loss=loss_for(model,forward(model,words,device,'word'),words,device,'word')
                if not torch.isfinite(word_loss):
                    raise FloatingPointError(f'Nonfinite word loss in {config["id"]}')
                (WORD_LOSS_WEIGHT*word_loss/word_steps).backward()
                word_loss_total+=float(word_loss.detach())*len(words['sample_ids'])
                word_exposure.update(words['source_counts'])
            nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
        if epoch_timed_out:
            if not history:
                raise TimeoutError(f'No complete epoch before cutoff for {config["id"]}')
            break
        selected=predict(model,validation,vocabulary,device)
        ref=[r['ref'] for r in selected]
        hyp=[r['hyp'] for r in selected]
        score=sequence_metrics(ref,hyp)
        multi=[r for r in selected if len(r['ref'])>=2]
        multi_wer=sequence_metrics([r['ref'] for r in multi],[r['hyp'] for r in multi])['wer'] if multi else score['wer']
        rank=(multi_wer,score['wer']) if config['task']=='sentence' else (1-score['sentence_exact_match'],0.)
        log={'epoch':epoch,'loss':total_loss/len(epoch_rows),'selection_wer':score['wer'],
             'selection_multi_wer':multi_wer,'selection_exact':score['sentence_exact_match'],
             'wall_sec':time.monotonic()-start,'source_exposure':dict(exposure),
             'peak_vram_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else None}
        if word_data:
            log.update(word_loss=word_loss_total/len(word_rows),word_source_exposure=dict(word_exposure))
        history.append(log)
        if rank<best_rank:
            best_rank,best_epoch=rank,epoch
            save_torch(best,{'identity':identity,'model':model.state_dict(),'config':config,'vocabulary':vocabulary,
                             'epoch':epoch,'model_args':model.recognizer.model_args,'word_vocabulary':word_vocabulary})
        save_torch(last,{'identity':identity,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                         'history':history,'best_rank':best_rank,'best_epoch':best_epoch,'rng':capture_rng()})
        save(directory/'history.json',history)
        tracker.log_epochs(history)  # after checkpoints are on disk
        print(config['id'],json.dumps(log,ensure_ascii=False),flush=True)
    model.load_state_dict(torch.load(best,map_location='cpu',weights_only=False)['model'])
    checkpoint_sha256=digest(best)
    results=evaluate(model,evaluation,vocabulary,device,config['task'],directory/'evaluation',checkpoint_sha256)
    word_results=evaluate(model,word_data['evaluation'],word_vocabulary,device,'word',directory/'word-evaluation',
                          checkpoint_sha256) if word_data else {}
    result={'identity':identity,'configuration':config,'history':history,'best_epoch':best_epoch,
            'checkpoint_sha256':digest(best),'checkpoint_bytes':best.stat().st_size,
            'parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'train_samples':len(train),'test_evidence':results,
            'word_train_samples':len(word_data['train']) if word_data else 0,'word_test_evidence':word_results}
    save(ready,result)
    tracker.log_final(result,directory)
    return result



def evaluate(model,evaluation,vocabulary,device,task,directory,checkpoint_sha256):
    results={}
    for source, sets in evaluation.items():
        raw_cal=predict(model,sets['calibration'],vocabulary,device,details=True,task=task)
        raw_dev=predict(model,sets['selection'],vocabulary,device,details=True,task=task)
        profiles={k:fit_profile(raw_cal,raw_dev,k) for k in ('sentence','token','question')}
        source_out=directory/source
        save(source_out/'calibration-predictions.json',raw_cal)
        save(source_out/'profiles.json',{'checkpoint_sha256':checkpoint_sha256,'input_source':source,'profiles':profiles})
        results[source]={}
        for split in ('selection','test','partial_test'):
            predictions=raw_dev if split=='selection' else predict(model,sets[split],vocabulary,device,details=True,timed=True,task=task)
            save(source_out/f'{split}-predictions.json',predictions)
            usable=summarize(predictions,vocabulary,profiles,task)
            missing=sets.get(f'{split}_rejected',[])
            if missing:
                full=predictions+[{'sample_id':r['sample_id'],'signer':r['signer_id'],'angle':r['angle'],
                                   'ref':r['glosses'],'hyp':[]} for r in missing]
                usable['expected_scope']=summarize(full,vocabulary,{},task)
                usable['qa_rejected']=len(missing)
            results[source][split]=usable
    return results
