"""Evaluate an unchanged checkpoint with REAL06 calibration and REAL17 testing."""
import argparse
import json
from pathlib import Path

import torch

from cv_pipeline.sequence import file_sha256
from cv_pipeline.sentence_runtime import write_json

from .engine import evaluate
from .train import load_inputs
from ..models import Recognizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--sentence-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = state['config']
    vocabulary = state['vocabulary']
    model = Recognizer(config['architecture'],len(vocabulary),config['task'],config['ablation'],
                       len(state.get('word_vocabulary',{})),model_args=state.get('model_args')).to(args.device)
    model.load_state_dict(state['model'], strict=True)
    _, _, evaluation = load_inputs(args.sentence_manifest.resolve(),args.output/'features',vocabulary,False)
    results = evaluate(model,evaluation,vocabulary,args.device,'sentence',args.output,file_sha256(args.checkpoint))
    write_json(args.output/'metrics.json',results)
    print(json.dumps(results,ensure_ascii=False))


if __name__ == '__main__':
    main()
