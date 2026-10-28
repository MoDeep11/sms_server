"""Preserve prior experiments; measure ST-GCN and seed42 controls on one GPU.

Run with ai/.venv-gpu/bin/python. No training or checkpoint selection occurs.
Raw measurements stay in ignored artifacts; the compact evidence is tracked.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / 'ai/artifacts'
OUTPUT = ARTIFACTS / 'sentence-gpu-latency-final-20261028'
MANIFEST = ARTIFACTS / 'sentence-benchmark-v1/data/sentences.jsonl'
PANEL = ARTIFACTS / 'sentence-bilstm-gpu-benchmark-v1/latency/latency_samples.json'
SOURCES = {
    'bilstm': ARTIFACTS / 'sentence-bilstm-gpu-benchmark-v1',
    'tcn': ARTIFACTS / 'sentence-tcn-gpu-benchmark-v1',
    'stgcn': ARTIFACTS / 'sentence-stgcn-gpu-seed42-v1',
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def source_root(model, row):
    return Path(row.get('source_root', SOURCES[model]))


def gpu_snapshot():
    return subprocess.check_output([
        'nvidia-smi', '-i', '1',
        '--query-gpu=index,name,uuid,driver_version,memory.used,utilization.gpu,temperature.gpu,clocks.sm',
        '--format=csv,noheader',
    ], text=True).strip()


def require_idle():
    apps = subprocess.check_output([
        'nvidia-smi', '-i', '1', '--query-compute-apps=pid', '--format=csv,noheader,nounits',
    ], text=True).strip()
    if apps:
        raise RuntimeError('GPU 1 has another compute workload; do not measure contended latency: ' + apps)


def verify_stgcn(seed):
    """Compare CUDA eager and CUDA export to every preserved CPU prediction."""
    import numpy as np
    import torch
    from cv_pipeline.sequence import decode_glosses, feature_path_for, feature_receipt, read_sentence_manifest
    from cv_pipeline.sentence_runtime import load_sentence_checkpoint, environment
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    row = next(r for r in read(SOURCES['stgcn'] / 'reports/summary.json')['rows'] if r['seed'] == seed)
    src = source_root('stgcn', row)
    checkpoint = src / f'runs/stgcn/seed-{seed}/best.pt'
    package = src / f'exports/stgcn/seed-{seed}'
    device = torch.device('cuda')
    if torch.__version__ != '2.9.1+cu126' or torch.cuda.device_count() != 1:
        raise RuntimeError('Pinned CUDA runtime and exactly one visible GPU required')
    model, ckpt = load_sentence_checkpoint(checkpoint, device)
    exported = torch.jit.load(str(package / 'model-scripted.pt'), map_location=device).eval()
    ids = {i: g for g, i in ckpt['gloss_to_id'].items()}
    lookup = {r['sample_id']: r for r in read_sentence_manifest(MANIFEST)}
    result = {}
    with torch.inference_mode():
        for split in ('val', 'test'):
            path = src / f'predictions/stgcn/seed-{seed}/{split}/predictions.jsonl'
            predictions = [json.loads(line) for line in path.read_text().splitlines()]
            rejected = 0
            for prediction in predictions:
                if prediction.get('input_status') == 'qa_rejected':
                    if prediction['predicted_glosses'] != []:
                        raise ValueError('Rejected source must retain empty prediction')
                    rejected += 1
                    continue
                record = lookup[prediction['sample_id']]
                receipt = feature_receipt(MANIFEST, record)
                feature = feature_path_for(MANIFEST, record)
                if sha(feature) != receipt['feature_sha256']:
                    raise ValueError('Feature changed: ' + str(feature))
                with np.load(feature, allow_pickle=False) as z:
                    x = torch.from_numpy(z['features'].copy()).unsqueeze(0).to(device)
                lengths = torch.tensor([receipt['frames']])
                mask = torch.ones(1, receipt['frames'], dtype=torch.bool, device=device)
                eager = decode_glosses(model(x, mask), lengths, ids)[0]
                deploy = decode_glosses(exported(x, lengths.to(device)), lengths, ids)[0]
                if eager != prediction['predicted_glosses'] or deploy != eager:
                    raise ValueError('CUDA/CPU/export prediction differs: ' + record['sample_id'])
            result[split] = {
                'sentences': len(predictions), 'qa_rejected': rejected,
                'identical_cpu_cuda_eager_and_cuda_export_gloss_arrays': True,
                'predictions_sha256': sha(path),
            }
    write(OUTPUT / f'cuda-equivalence/seed-{seed}.json', {
        'checkpoint_sha256': sha(checkpoint), 'export_sha256': sha(package / 'model-scripted.pt'),
        'environment': environment(), 'splits': result,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-stgcn', type=int, choices=(42, 123, 2026))
    args = parser.parse_args()
    if args.verify_stgcn is not None:
        verify_stgcn(args.verify_stgcn)
        return
    if OUTPUT.exists():
        raise FileExistsError('Use a new versioned output directory; never overwrite prior trials')
    require_idle()
    summaries = {m: read(p / 'reports/summary.json') for m, p in SOURCES.items()}
    preserved = {str(p / 'reports/summary.json'): sha(p / 'reports/summary.json') for p in SOURCES.values()}
    preserved.update({str(p): sha(p) for p in (ROOT / 'ai/src/cv_pipeline').glob('*.py')})
    plan = []
    for model in ('stgcn', 'tcn', 'bilstm'):
        for row in summaries[model]['rows']:
            if model != 'stgcn' and row['seed'] != 42:
                continue
            seed = row['seed']
            src = source_root(model, row)
            checkpoint = src / f'runs/{model}/seed-{seed}/best.pt'
            if sha(checkpoint) != row['checkpoint_sha256']:
                raise ValueError('Checkpoint changed')
            preserved[str(checkpoint)] = sha(checkpoint)
            for f in row['size']['files']:
                if sha(Path(f['path'])) != f['sha256']:
                    raise ValueError('Deployment package changed')
                preserved[f['path']] = f['sha256']
            plan.append((model, seed, checkpoint))
    for model, src in SOURCES.items():
        if sha(src / 'latency/latency_samples.json') != sha(PANEL):
            raise ValueError('Models have different latency input panels')
    env = {**os.environ, 'PYTHONPATH': str(ROOT / 'ai/src'), 'CUDA_VISIBLE_DEVICES': '1',
           'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '1',
           'LRU_CACHE_CAPACITY': '16', 'ONEDNN_PRIMITIVE_CACHE_CAPACITY': '16'}
    OUTPUT.mkdir(parents=True)
    protocol = {'started_utc': datetime.now(timezone.utc).isoformat(), 'physical_gpu': 1,
                'gpu_before': gpu_snapshot(), 'manifest_sha256': sha(MANIFEST),
                'panel_sha256': sha(PANEL), 'runner_sha256': sha(Path(__file__)),
                'preserved_sha256': preserved,
                'plan': [{'model': m, 'seed': s, 'checkpoint': str(c)} for m, s, c in plan]}
    write(OUTPUT / 'protocol.json', protocol)
    for model, seed, checkpoint in plan:
        for index in range(3):
            require_idle()
            target = OUTPUT / f'latency/{model}/seed-{seed}/process-{index}'
            print(f'Measuring {model} seed={seed} process={index}', flush=True)
            write(OUTPUT / 'status.json', {'status': 'running', 'model': model, 'seed': seed, 'process': index})
            command = [sys.executable, '-m', 'cv_pipeline.benchmark_sentence_latency',
                       '--manifest', str(MANIFEST), '--checkpoint', str(checkpoint), '--panel', str(PANEL),
                       '--output', str(target), '--process-index', str(index), '--threads', '4',
                       '--device', 'cuda', '--warmups', '20', '--repeats', '100']
            log = OUTPUT / f'{model}-{seed}-{index}.log'
            before = gpu_snapshot()
            with log.open('w') as handle:
                subprocess.run(command, env=env, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)
            write(target / 'invocation.json', {'command': command, 'gpu_before': before, 'gpu_after': gpu_snapshot()})
    for seed in (42, 123, 2026):
        require_idle()
        print(f'Verifying ST-GCN CUDA predictions/export seed={seed}', flush=True)
        with (OUTPUT / f'equivalence-{seed}.log').open('w') as handle:
            subprocess.run([sys.executable, str(Path(__file__)), '--verify-stgcn', str(seed)],
                           env=env, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)
    for path, digest in preserved.items():
        if sha(Path(path)) != digest:
            raise ValueError('Preserved source/result changed: ' + path)
    rows = []
    for model, seed, checkpoint in plan:
        measurements = []
        for index in range(3):
            path = OUTPUT / f'latency/{model}/seed-{seed}/process-{index}/latency.json'
            value = read(path)
            if (value['device'] != 'cuda' or value['checkpoint_sha256'] != sha(checkpoint)
                    or value['panel_sha256'] != sha(PANEL) or value['errors'] != 0):
                raise ValueError('Invalid latency provenance')
            if value['groups']['actual_val_distribution']['recognition_ms']['all']['count'] != 1181:
                raise ValueError('Incomplete actual validation population')
            trials = path.with_name('trials.jsonl')
            if sha(trials) != value['raw_trials_sha256']:
                raise ValueError('Raw latency trials changed')
            measurements.append({'path': str(path.relative_to(ROOT)), 'sha256': sha(path), **value})
        groups = {}
        for scope in ('model_only_ms', 'recognition_ms'):
            groups[scope] = {}
            for percentile in ('p50_ms', 'p95_ms'):
                numbers = [m['groups']['actual_val_distribution'][scope]['all'][percentile] for m in measurements]
                groups[scope][percentile] = {'process_median': statistics.median(numbers), 'process_values': numbers}
        rows.append({'model': model, 'seed': seed, 'checkpoint_sha256': sha(checkpoint),
                     'actual_val_distribution': groups, 'measurements': measurements})
    evidence = {
        'status': 'completed', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'protocol': protocol, 'gpu_after': gpu_snapshot(), 'rows': rows,
        'quality_and_size': {m: {'summary_path': str((p / 'reports/summary.json').relative_to(ROOT)),
                                'summary_sha256': sha(p / 'reports/summary.json'),
                                'test_aggregate': summaries[m]['aggregate'].get('test', summaries[m]['aggregate']),
                                'validation_multi': {k: {'mean': statistics.mean(r['validation']['closed_multi'][k] for r in summaries[m]['rows']),
                                                        'sample_std': statistics.stdev(r['validation']['closed_multi'][k] for r in summaries[m]['rows'])}
                                                     for k in ('aligned_token_macro_f1_ref_supported', 'wer')},
                                'seed42_size': next(r['size'] for r in summaries[m]['rows'] if r['seed'] == 42)}
                             for m, p in SOURCES.items()},
        'stgcn_cuda_equivalence': {str(s): read(OUTPUT / f'cuda-equivalence/seed-{s}.json') for s in (42, 123, 2026)},
        'preservation_verified': True,
    }
    write(OUTPUT / 'evidence.json', evidence)
    write(ROOT / 'ai/config/benchmark-evidence-gpu-final-20261028.json', evidence)
    write(OUTPUT / 'status.json', {'status': 'completed', 'completed_utc': evidence['completed_utc']})
    print('Completed and preservation verified', flush=True)


if __name__ == '__main__':
    main()
