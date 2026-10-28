"""Measure recognition without a preceding model-only call on the same request.

The legacy protocol is preserved. This supplement uses the same checkpoints,
panel, hardware, precision, thread count, warmups and repetitions for all models.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import run_gpu_latency_final as campaign

OUTPUT = campaign.OUTPUT / 'recognition-isolated'


def measure(model_name, process_index):
    import numpy as np
    import torch
    from cv_pipeline.benchmark_sentence_latency import distribution, timed_ms
    from cv_pipeline.sequence import decode_glosses
    from cv_pipeline.sentence_runtime import environment, load_sentence_checkpoint

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if torch.__version__ != '2.9.1+cu126' or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Pinned Torch/CUDA runtime and one visible GPU required')
    row = next(r for r in campaign.read(campaign.SOURCES[model_name] / 'reports/summary.json')['rows'] if r['seed'] == 42)
    checkpoint = campaign.source_root(model_name, row) / f'runs/{model_name}/seed-42/best.pt'
    if campaign.sha(checkpoint) != row['checkpoint_sha256']:
        raise ValueError('Checkpoint changed')
    panel = campaign.read(campaign.PANEL)
    if panel['manifest_sha256'] != campaign.sha(campaign.MANIFEST):
        raise ValueError('Manifest changed')
    device = torch.device('cuda')

    def prepare(record):
        path = Path(record['features_path'])
        if campaign.sha(path) != record['feature_sha256']:
            raise ValueError('Feature changed')
        with np.load(path, allow_pickle=False) as z:
            values = z['features'][:record['T']].copy()
        return (torch.from_numpy(values).unsqueeze(0), torch.ones(1, record['T'], dtype=torch.bool),
                torch.tensor([record['T']]))

    first = prepare(panel['balanced_panel'][0])
    started = time.perf_counter_ns()
    model, ckpt = load_sentence_checkpoint(checkpoint, device)
    ids = {i: g for g, i in ckpt['gloss_to_id'].items()}

    def recognize(inputs):
        x, mask, lengths = inputs
        return decode_glosses(model(x.to(device), mask.to(device)), lengths, ids)

    raw = []
    with torch.inference_mode():
        recognize(first)
        torch.cuda.synchronize(device)
        cold_ms = (time.perf_counter_ns() - started) / 1e6
        for bucket in ('short', 'medium', 'long'):
            group = [(r, prepare(r)) for r in panel['balanced_panel'] if r['bucket'] == bucket]
            for repeat in range(120):
                record, inputs = group[repeat % len(group)]
                _, elapsed = timed_ms(lambda: recognize(inputs), device)
                if repeat >= 20:
                    raw.append({'sample_id': record['sample_id'], 'T': record['T'], 'bucket': bucket,
                                'panel': 'balanced_panel', 'repeat': repeat - 20,
                                'process_index': process_index, 'latency_ms': elapsed})
        for record in panel['population']:
            inputs = prepare(record)
            # No model-only, GPU input pre-transfer, or same-request dry run.
            _, elapsed = timed_ms(lambda: recognize(inputs), device)
            raw.append({'sample_id': record['sample_id'], 'T': record['T'], 'bucket': record['bucket'],
                        'panel': 'actual_val_distribution', 'repeat': 0,
                        'process_index': process_index, 'latency_ms': elapsed})
    target = OUTPUT / model_name / f'process-{process_index}'
    if target.exists():
        raise FileExistsError(target)
    target.mkdir(parents=True)
    raw_path = target / 'trials.jsonl'
    import json
    raw_path.write_text(''.join(json.dumps(r) + '\n' for r in raw))
    groups = {}
    for panel_name in ('balanced_panel', 'actual_val_distribution'):
        selected = [r for r in raw if r['panel'] == panel_name]
        groups[panel_name] = {'all': distribution([r['latency_ms'] for r in selected])}
        for bucket in ('short', 'medium', 'long'):
            groups[panel_name][bucket] = distribution([r['latency_ms'] for r in selected if r['bucket'] == bucket])
    campaign.write(target / 'latency.json', {
        'status': 'completed', 'model': model_name, 'seed': 42, 'process_index': process_index,
        'scope': 'recognition_only_no_paired_forward', 'prior_forward_for_each_request': False,
        'checkpoint_sha256': campaign.sha(checkpoint), 'panel_sha256': campaign.sha(campaign.PANEL),
        'runtime': 'eager', 'precision': 'FP32', 'device': 'cuda', 'batch_size': 1, 'concurrency': 1,
        'cpu_threads': 4, 'interop_threads': 1, 'warmups_per_bucket': 20, 'trials_per_bucket': 100,
        'cold_start_ms': cold_ms, 'groups': groups, 'raw_trials_sha256': campaign.sha(raw_path),
        'environment': environment(), 'session_e2e_ms': None,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=tuple(campaign.SOURCES))
    parser.add_argument('--process-index', type=int, default=0)
    args = parser.parse_args()
    if args.model:
        measure(args.model, args.process_index)
        return
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    campaign.require_idle()
    OUTPUT.mkdir(parents=True)
    env = {**os.environ, 'PYTHONPATH': str(campaign.ROOT / 'ai/src'), 'CUDA_VISIBLE_DEVICES': '1',
           'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '1',
           'LRU_CACHE_CAPACITY': '16', 'ONEDNN_PRIMITIVE_CACHE_CAPACITY': '16'}
    source_hashes = {str(p): campaign.sha(p) for p in (campaign.ROOT / 'ai/src/cv_pipeline').glob('*.py')}
    snapshots = []
    for model in ('stgcn', 'tcn', 'bilstm'):
        for index in range(3):
            campaign.require_idle()
            print(f'Isolated recognition {model} process={index}', flush=True)
            campaign.write(OUTPUT / 'status.json', {'status': 'running', 'model': model, 'process': index})
            snapshots.append({'model': model, 'process': index, 'gpu_before': campaign.gpu_snapshot()})
            with (OUTPUT / f'{model}-{index}.log').open('w') as handle:
                subprocess.run([sys.executable, str(Path(__file__)), '--model', model, '--process-index', str(index)],
                               cwd=campaign.ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
    for path, digest in source_hashes.items():
        if campaign.sha(Path(path)) != digest:
            raise ValueError('Shared runtime changed')
    models = {}
    for model in campaign.SOURCES:
        measurements = [campaign.read(OUTPUT / model / f'process-{i}/latency.json') for i in range(3)]
        for v in measurements:
            if v['groups']['actual_val_distribution']['all']['count'] != 1181:
                raise ValueError('Incomplete validation distribution')
        models[model] = {'measurements': measurements}
        for percentile in ('p50_ms', 'p95_ms'):
            numbers = [v['groups']['actual_val_distribution']['all'][percentile] for v in measurements]
            models[model][percentile] = {'process_median': statistics.median(numbers), 'process_values': numbers}
    value = {'status': 'completed', 'completed_utc': datetime.now(timezone.utc).isoformat(),
             'reason': 'remove model-only warm-state priming immediately before each recognition request',
             'physical_gpu': 1, 'runner_sha256': campaign.sha(Path(__file__)),
             'snapshots': snapshots, 'shared_source_sha256': source_hashes, 'models': models}
    campaign.write(OUTPUT / 'evidence.json', value)
    evidence_path = campaign.ROOT / 'ai/config/benchmark-evidence-gpu-final-20261028.json'
    evidence = campaign.read(evidence_path)
    evidence['recognition_isolated'] = value
    campaign.write(evidence_path, evidence)
    campaign.write(OUTPUT / 'status.json', {'status': 'completed', 'completed_utc': value['completed_utc']})
    print('Isolated recognition complete', flush=True)


if __name__ == '__main__':
    main()
