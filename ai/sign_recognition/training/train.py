"""Train a reproducible native15 model from portable verified feature manifests."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from cv_pipeline.sequence import ctc_required_frames, file_sha256

from ..preprocessing import load_landmarks
from . import engine

PACKAGE = Path(__file__).parents[1]
SPLITS = {'REAL06': 'calibration', 'REAL08': 'selection', 'REAL17': 'test'}


def prepare_manifest(path, cache, vocabulary):
    """Accept NPZ landmark inputs or a previously verified mmap cache manifest."""
    rows = []
    base = path.parent
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row['signer_id'] == 'REAL18':
            continue
        if not 1 <= int(row['signer_id'][4:]) <= 17:
            raise ValueError('Expected REAL01–17')
        if not set(row['glosses']) <= vocabulary.keys():
            raise ValueError(f"Out-of-vocabulary reference in {row['sample_id']}")
        row['split'] = SPLITS.get(row['signer_id'], 'train')
        row.setdefault('sample_uid', row['sample_id'])
        row.setdefault('source', 'mediapipe')
        row.setdefault('question', -1)
        if row['question'] not in (-1, 0, 1):
            raise ValueError('question must be -1, 0, or 1')
        row.setdefault('angle', row['sample_id'].rsplit('_', 1)[-1])
        if 'cache' in row:
            folder = Path(row['cache'])
            row['cache'] = str(folder if folder.is_absolute() else base / folder)
        else:
            npz = Path(row['landmarks'])
            row['landmarks'] = str(npz if npz.is_absolute() else base / npz)
            row['landmarks_sha256'] = file_sha256(Path(row['landmarks']))
            if row.get('auxiliary'):
                aux = Path(row['auxiliary'])
                row['auxiliary'] = str(aux if aux.is_absolute() else base / aux)
                row['auxiliary_sha256'] = file_sha256(Path(row['auxiliary']))
        rows.append(row)
    if not rows:
        raise ValueError(f'Empty manifest {path}')
    ids = [(r['sample_uid'], r['source']) for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate input sample/source')
    new = [row for row in rows if 'cache' not in row]
    if new:
        cache.mkdir(parents=True, exist_ok=True)
        lengths = []
        for row in new:
            x = load_landmarks(Path(row['landmarks']))
            lengths.append(len(x))
        total = sum(lengths)
        features = np.lib.format.open_memmap(cache/'features.npy', mode='w+', dtype=np.float32, shape=(total,465))
        aux = np.lib.format.open_memmap(cache/'aux.npy', mode='w+', dtype=np.float32, shape=(total,2))
        offset = 0
        for row, length in zip(new, lengths):
            if file_sha256(Path(row['landmarks'])) != row['landmarks_sha256']:
                raise ValueError('Landmark file changed during preparation')
            x = load_landmarks(Path(row['landmarks']))
            features[offset:offset+length] = x
            if ((x[:,338:358] > .5).sum(1) >= 8).sum() < 3:
                row['question'] = -1
            unknown = np.full(length, -1, np.float32)
            quality = (x[:,296:370] > .5).mean(1)
            with np.load(row['landmarks'], allow_pickle=False) as npz:
                if 'unknown_weak_target' in npz:
                    unknown = npz['unknown_weak_target'][:length]
                if 'quality' in npz:
                    quality = npz['quality'][:length]
            if row.get('auxiliary'):
                path = Path(row['auxiliary'])
                if file_sha256(path) != row['auxiliary_sha256']:
                    raise ValueError('Auxiliary data changed during preparation')
                with np.load(path, allow_pickle=False) as data:
                    if str(data['base_sha256']) != row['landmarks_sha256']:
                        raise ValueError('A/C checksum linkage differs')
                    with np.load(row['landmarks'], allow_pickle=False) as core:
                        if not np.array_equal(core['timestamp_sec'], data['timestamp_sec']):
                            raise ValueError('A/C timestamps differ')
                    unknown = data['unknown_weak_target'][:length]
                    score = np.clip(data['detector_score'][:length], 0, 1)
                    if score.shape != (length, 74):
                        raise ValueError('Expected detector_score [T,74]')
                    quality = (score * (x[:,296:370] > .5)).mean(1)
                    row['question'] = (int(data['question_label'])
                                       if bool(data['question_source_label_valid']) else -1)
                    if ((x[:,338:358] > .5).sum(1) >= 8).sum() < 3:
                        row['question'] = -1
            if unknown.shape != (length,) or not np.isin(unknown, (-1,0,1)).all():
                raise ValueError('Expected masked weak unknown target [T]')
            if quality.shape != (length,) or not np.isfinite(quality).all() or np.any((quality<0)|(quality>1)):
                raise ValueError('Expected observation quality [T] in [0,1]')
            aux[offset:offset+length,0] = unknown
            aux[offset:offset+length,1] = quality
            row.update(cache=str(cache), frames=length, start=offset, end=offset+length)
            offset += length
        features.flush()
        aux.flush()
    for row in rows:
        if row['frames'] < ctc_required_frames(row['glosses']):
            raise ValueError(f"Insufficient CTC input frames for {row['sample_id']}")
    return rows


def load_inputs(manifest, output, vocabulary, paired):
    rows = prepare_manifest(manifest, output, vocabulary)
    by_source = {}
    for source in sorted({r['source'] for r in rows}):
        by_source[source] = {name: [r for r in rows if r['source']==source and r['split']==name]
                             for name in ('train','calibration','selection','test','partial_test')}
    if 'mediapipe' not in by_source:
        raise ValueError('MediaPipe inputs are required')
    train = by_source['mediapipe']['train']
    if paired:
        if 'dwpose' not in by_source:
            raise ValueError('Paired training requires DWPose')
        alternate = {r['sample_uid']: r for r in by_source['dwpose']['train']}
        if any(r['sample_uid'] not in alternate for r in train):
            raise ValueError('Paired Train samples differ')
        if any(alternate[r['sample_uid']]['glosses'] != r['glosses'] for r in train):
            raise ValueError('Paired Train references differ')
        train = [dict(r, alternate=alternate[r['sample_uid']]) for r in train]
    evaluation = {source: {key:value for key,value in sets.items() if key != 'train'}
                  for source,sets in by_source.items()}
    if not train or not all(by_source['mediapipe'][name] for name in ('calibration','selection','test')):
        raise ValueError('Expected nonempty Train, REAL06, REAL08 and REAL17 splits')
    for row in train:
        if row.get('alternate') and row['alternate']['split'] != 'train':
            raise ValueError('Alternate source must belong to Train')
    return train, by_source['mediapipe']['selection'], evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config.yaml'))
    parser.add_argument('--sentence-manifest', type=Path, required=True)
    parser.add_argument('--word-manifest', type=Path)
    parser.add_argument('--model', choices=('tcn','bilstm','stgcn'), default='tcn')
    parser.add_argument('--joint', action='store_true')
    parser.add_argument('--seed', type=int, choices=(42,123,2026))
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    args = parser.parse_args()
    spec = yaml.safe_load(args.config.read_text())
    if spec['batch_size'] < 1 or spec['learning_rate'] <= 0:
        raise ValueError('Expected positive batch size and learning rate')
    if spec['batch_size'] != engine.BATCH_SIZE:
        raise ValueError('This evaluated recipe requires batch_size 8')
    fixed = {'optimizer':'AdamW', 'weight_decay':.0001, 'dropout':.2,
             'word_loss_weight':.3, 'auxiliary_loss_weight':.2, 'gradient_clip':5.}
    if any(spec[key] != value for key, value in fixed.items()):
        raise ValueError('The supplied config differs from the evaluated training recipe')
    if args.epochs is not None and args.epochs < 1:
        parser.error('--epochs must be positive')
    if spec['epochs'] < 1 or spec['patience'] < 1 or spec['threads'] < 1:
        raise ValueError('Expected positive epochs, patience, and threads')
    if spec['fps'] != 15 or spec['precision'] != 'fp32':
        raise ValueError('Expected native15 FP32 recipe')
    torch.set_num_threads(spec['threads'])
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    engine.CAMPAIGN = args.output.resolve()
    vocabulary = json.loads((PACKAGE/'vocabulary.json').read_text())
    train, validation, evaluation = load_inputs(args.sentence_manifest.resolve(), args.output/'sentence-features',
                                               vocabulary, args.joint)
    word = None
    if args.joint:
        if args.word_manifest is None:
            parser.error('--joint requires --word-manifest')
        word_vocab = json.loads(Path(__file__).with_name('emergency_vocabulary.json').read_text())
        word_train, _, word_eval = load_inputs(args.word_manifest.resolve(), args.output/'word-features',
                                              word_vocab, True)
        if any(len(row['glosses']) != 1 for row in word_train):
            raise ValueError('The word head requires isolated single-gloss references')
        word = {'train':word_train,'evaluation':word_eval,'vocabulary':word_vocab}
    seeds = [args.seed] if args.seed is not None else spec['seeds']
    for seed in seeds:
        config = {'id':f"{args.model}-{'joint' if args.joint else 'sentence'}-seed{seed}",
                  'architecture':args.model,'task':'sentence','ablation':'all' if args.joint else 'baseline',
                  'seed':seed,'epochs':args.epochs or spec['epochs'],'patience':spec['patience'],
                  'mixture':'paired' if args.joint else 'extracted','fps':15,
                  'batch_size':8,'precision':'fp32','lr':spec['learning_rate'],'max_signer':17,
                  'weight_decay':spec['weight_decay'],
                  'model_args':{**spec['architectures'][args.model], 'input_size':465, 'dropout':spec['dropout']},
                  'recipe_sha256':file_sha256(args.config),'code_sha256':file_sha256(Path(__file__)),
                  'manifest_sha256':file_sha256(args.sentence_manifest)}
        if args.word_manifest:
            config['word_manifest_sha256'] = file_sha256(args.word_manifest)
        engine.run_training(config,train,validation,evaluation,vocabulary,args.device,word)


if __name__ == '__main__':
    main()
