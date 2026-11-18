"""Export 3seed benchmark evidence and a selected native15 checkpoint bundle."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics

from cv_pipeline.sequence import file_sha256
from cv_pipeline.sentence_runtime import write_json

SEEDS = {42,123,2026}


def reference_digest(path):
    rows = json.loads(path.read_text())
    actual = [(r['sample_id'],r['signer'],r['angle'],r['ref']) for r in rows]
    return hashlib.sha256(json.dumps(actual,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def export(runs, output):
    results = []
    for path in sorted((runs/'models').glob('*/result.json')):
        result = json.loads(path.read_text())
        if result['configuration'].get('max_signer') == 17:
            results.append((path.parent,result))
    if not results:
        raise ValueError('No REAL01–17 benchmark results')
    groups = defaultdict(set)
    rows = []
    expected_refs = {}
    candidates = []
    for path,result in results:
        config = result['configuration']
        arch = config['architecture']
        joint = bool(result.get('word_train_samples'))
        recipe = f"{arch}-{'md-joint-all' if joint else 'mediapipe-sentence'}"
        groups[recipe].add(config['seed'])
        checkpoint = path/'best.pt'
        if file_sha256(checkpoint) != result['checkpoint_sha256']:
            raise ValueError(f'Checkpoint changed after benchmark {path}')
        selected = result['test_evidence']['mediapipe']['selection']
        selected_all = selected['all']
        selected_multi = selected.get('multi',selected_all)
        candidates.append(((selected_multi['wer'],selected_all['wer'],arch,config['seed']),path,result,recipe))
        for task,key,subdir in (('sentence','test_evidence','evaluation'),('word','word_test_evidence','word-evaluation')):
            for source,splits in result[key].items():
                scope = (task,source)
                prediction_path = path/subdir/source/'test-predictions.json'
                reference_sha = reference_digest(prediction_path)
                predictions = json.loads(prediction_path.read_text())
                supported_labels = len({token for row in predictions for token in row['ref']})
                if scope in expected_refs and expected_refs[scope] != reference_sha:
                    raise ValueError(f'Test references differ for {scope}')
                expected_refs[scope] = reference_sha
                metrics = splits['test']
                quality = metrics.get('all',{})
                word = task=='word'
                latency = metrics['batch1_ms']
                rows.append({
                    'architecture':arch, 'recipe':recipe, 'seed':config['seed'],
                    'task':task, 'input_source':source, 'test_signers':'REAL17', 'samples':metrics['n'],
                    'utterance_groups':len({row['sample_id'].rsplit('_',1)[0] for row in predictions}),
                    'supported_labels':supported_labels, 'macro_f1_scope':'reference_supported',
                    'macro_f1':metrics['macro_f1'] if word else quality['aligned_token_macro_f1_ref_supported'],
                    'wer':'' if word else quality['wer'],
                    'exact_or_top1':metrics['accuracy'] if word else quality['sentence_exact_match'],
                    'p50_latency_ms':latency['p50'], 'p95_latency_ms':latency['p95'],
                    'checkpoint_bytes':result['checkpoint_bytes'],
                    'model_size_mib':result['checkpoint_bytes']/2**20,
                    'active_parameters':result['parameters'], 'selected_epoch':result['best_epoch'],
                    'trained_epochs':len(result['history']), 'precision':'fp32',
                    'gpu':'RTX 2080 Ti', 'fps':15,
                    'test_reference_sha256':reference_sha, 'checkpoint_sha256':result['checkpoint_sha256'],
                })
    if len(groups) != 4 or any(seeds != SEEDS for seeds in groups.values()):
        raise ValueError(f'Expected four recipes with all three seeds, got {dict(groups)}')
    for arch in ('bilstm','tcn','stgcn'):
        if f'{arch}-mediapipe-sentence' not in groups:
            raise ValueError(f'Missing baseline {arch}')
    output.mkdir(parents=True,exist_ok=True)
    with (output/'results/benchmark.csv').open('w',newline='') as dest:
        writer = csv.DictWriter(dest,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    stats = {}
    for recipe in groups:
        cells = [r for r in rows if r['recipe']==recipe and r['task']=='sentence' and r['input_source']=='mediapipe']
        stats[recipe] = {key:{'mean':statistics.mean(r[key] for r in cells),
                            'sample_sd':statistics.stdev(r[key] for r in cells)}
                        for key in ('macro_f1','wer','exact_or_top1','p95_latency_ms')}
    dev = {}
    for recipe in groups:
        ranks = [item[0] for item in candidates if item[3] == recipe]
        dev[recipe] = {'multi_wer_mean':statistics.mean(item[0] for item in ranks),
                       'all_wer_mean':statistics.mean(item[1] for item in ranks)}
    winning_recipe = min(dev, key=lambda recipe:(dev[recipe]['multi_wer_mean'],
                                                 dev[recipe]['all_wer_mean'],recipe))
    rank,path,result,recipe = min((item for item in candidates if item[3] == winning_recipe),
                                 key=lambda item:item[0])
    config = result['configuration']
    checkpoint = json.loads((path/'config.json').read_text())
    profile = json.loads((path/'evaluation/mediapipe/profiles.json').read_text())
    profile.update(schema_version='sms-native15-profile-v1',input_adaptation='native15',
                   model_name=config['architecture'],seed=config['seed'],
                   abstention_threshold=profile['profiles']['sentence'].get('threshold'))
    selection = {
        'selection_rule':'Lowest three-seed mean REAL08 multi-gloss WER, then mean all WER. Within that recipe choose the seed with lowest REAL08 multi-gloss/all WER. Epochs use REAL08.',
        'recipe_selection':dev,
        'selected_recipe':recipe,'architecture':config['architecture'],'seed':config['seed'],
        'environment':checkpoint['environment'],
        'train_sentence_samples':result['train_samples'],
        'train_word_samples':result['word_train_samples'],
        'selected_epoch':result['best_epoch'],'checkpoint_sha256':result['checkpoint_sha256'],
        'checkpoint_bytes':result['checkpoint_bytes'],
        'selection_multi_wer':rank[0], 'selection_all_wer':rank[1],
        'test_metrics':result['test_evidence']['mediapipe']['test'],
        'test_signers':['REAL17'],
        'test_sentences':result['test_evidence']['mediapipe']['test']['n'],
        'test_utterance_groups':len({row['sample_id'].rsplit('_',1)[0]
                                   for row in json.loads((path/'evaluation/mediapipe/test-predictions.json').read_text())}),
        'test_usage':'REAL17 is reused from the published seed42 evaluation. Training and checkpoint selection use REAL01–16 and REAL08.',
        'mean_and_sample_sd':stats,'seed_count':3,'max_epochs':6,
        'limitations':['One held-out signer with five views per utterance',
                       'Six-epoch handoff benchmark, further convergence has not been established',
                       'New sentence order, real camera environments and manually reviewed unknown require follow-up evaluation'],
    }
    write_json(output/'results/selection.json',selection)
    write_json(output/'vocabulary.json',checkpoint['vocabulary'])
    write_json(output/'inference_profile.json',profile)
    (output/'checkpoints').mkdir(exist_ok=True)
    shutil.copyfile(path/'best.pt',output/'checkpoints/best.pt')
    print(json.dumps({'selected_recipe':recipe,'seed':config['seed'],'source':str(path),
                      'sha256':result['checkpoint_sha256'],'csv_rows':len(rows)},ensure_ascii=False))
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,required=True)
    parser.add_argument('--package',type=Path,default=Path(__file__).parents[1])
    args = parser.parse_args()
    export(args.runs,args.package)


if __name__ == '__main__':
    main()
