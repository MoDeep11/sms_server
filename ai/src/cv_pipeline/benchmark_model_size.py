"""Audit active inference tensors and build a verified FP32 deployment package."""
from __future__ import annotations
import argparse
from pathlib import Path
import torch
from torch import nn
from .export_sequence import inference_wrapper
from .sentence_runtime import load_sentence_checkpoint,write_json
from .sequence import file_sha256,decode_glosses


def tensor_counts(registered: nn.Module, active: nn.Module) -> dict:
    parameters={id(p):p for p in registered.parameters()}
    used={id(p):p for p in active.parameters()}
    # Buffers are persistent unless explicitly listed in _non_persistent_buffers_set.
    buffers={id(b):b for module in active.modules() for name,b in module._buffers.items()
             if b is not None and name not in module._non_persistent_buffers_set}
    return {'registered_parameters':sum(p.numel() for p in parameters.values()),
            'trainable_parameters':sum(p.numel() for p in parameters.values() if p.requires_grad),
            'active_inference_parameters':sum(p.numel() for p in used.values()),
            'parameter_tensor_bytes':sum(p.numel()*p.element_size() for p in used.values()),
            'persistent_buffer_bytes':sum(b.numel()*b.element_size() for b in buffers.values())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):raise FileExistsError(a.output)
    model,ckpt=load_sentence_checkpoint(a.checkpoint,torch.device('cpu'))
    active=inference_wrapper(model).eval()
    scripted=torch.jit.script(active)
    vocab={i:g for g,i in ckpt['gloss_to_id'].items()}
    generator=torch.Generator().manual_seed(773)
    comparisons=[]
    with torch.inference_mode():
        for lengths in [torch.tensor([7]),torch.tensor([11,5]),torch.tensor([31,9,17])]:
            x=torch.randn(len(lengths),int(lengths.max()),465,generator=generator)
            if ckpt['model_name'] == 'stgcn':
                x[:,:,296:370] = torch.randint(0, 2, x[:,:,296:370].shape, generator=generator).float()
            mask=torch.arange(x.shape[1])[None,:]<lengths[:,None]
            original=model(x,mask);exported=scripted(x,lengths)
            torch.testing.assert_close(original,exported,atol=3e-6,rtol=3e-5)
            if decode_glosses(original,lengths,vocab)!=decode_glosses(exported,lengths,vocab):raise ValueError('export decoded tokens differ')
            comparisons.append({'lengths':lengths.tolist(),'max_logit_difference':float((original-exported).abs().max())})
    a.output.mkdir(parents=True,exist_ok=True)
    export_path=a.output/'model-scripted.pt';scripted.save(str(export_path))
    torch.save(active.state_dict(),a.output/'inference-weights.pt')
    # Reload serialized artifact; byte size is measured only after the final save.
    restored=torch.jit.load(str(export_path)).eval()
    with torch.inference_mode():torch.testing.assert_close(restored(x,lengths),scripted(x,lengths))
    write_json(a.output/'vocabulary.json',ckpt['gloss_to_id'])
    write_json(a.output/'runtime.json',{
        'task':ckpt['task'],'checkpoint_sha256':file_sha256(a.checkpoint),'torch':torch.__version__,
        'format':'TorchScript','precision':'FP32','blank_id':0,'decoder':'greedy-path-collapse-then-blank-removal',
        'features':'float32 [B,T,465]','lengths':'int64 [B]','output':'logits; decode only actual lengths',
        'provenance':ckpt['provenance'],'model_args':ckpt['model_args'],
        'preprocessing':'canonical74 pixel xy; shoulder center/scale; velocity, mask, hand-local, geometry; no temporal resampling',
        'preprocessing_source_sha256':file_sha256(Path(__file__).with_name('preprocess.py')),
        'time_policy':'full-sentence-no-resample-prefix-padding-v1'})
    # Source files are part of the package, so preprocessing/decoder behavior
    # can be reproduced; Torch/NumPy installation size is outside this boundary.
    sources = ('preprocess.py','canonical_schema.py','sequence.py','model.py')
    if ckpt['model_name'] == 'tcn':
        sources += ('sentence_tcn.py',)
    if ckpt['model_name'] == 'stgcn':
        sources += ('sentence_stgcn.py',)
    for name in sources:
        (a.output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    required=[export_path,a.output/'vocabulary.json',a.output/'runtime.json']+[a.output/name for name in sources]
    files=[{'path':str(path.resolve()),'bytes':path.stat().st_size,'sha256':file_sha256(path),'deployment_required':path in required} for path in required+[a.output/'inference-weights.pt']]
    result={**tensor_counts(model,active),'status':'completed','checkpoint_sha256':file_sha256(a.checkpoint),
            'trainable_state':'loaded end-of-run wrapper; no temporary encoder freeze',
            'inference_weights_bytes':(a.output/'inference-weights.pt').stat().st_size,'export_artifact_bytes':export_path.stat().st_size,
            'deployment_package_bytes':sum(path.stat().st_size for path in required),
            'training_checkpoint_bytes':{name:(a.checkpoint.parent/name).stat().st_size for name in ('best.pt','last.pt') if (a.checkpoint.parent/name).exists()},
            'files':files,'export_equivalence':comparisons,'dtype':'float32','format':'TorchScript'}
    write_json(a.output/'size.json',result);print(result['active_inference_parameters'],result['deployment_package_bytes'])

if __name__=='__main__':main()
