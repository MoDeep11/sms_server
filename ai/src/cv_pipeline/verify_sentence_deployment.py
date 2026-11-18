"""Re-evaluate the serialized deployment artifact on the same actual predictions."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
import numpy as np
from .sequence import read_sentence_manifest,feature_path_for,file_sha256,decode_glosses,feature_receipt
from .sentence_runtime import write_json
from .sentence_metrics import quality_scopes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--package',type=Path,required=True)
    p.add_argument('--predictions-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    script=torch.jit.load(str(a.package/'model-scripted.pt')).eval()
    mapping=json.loads((a.package/'vocabulary.json').read_text());ids={i:g for g,i in mapping.items()}
    lookup={r['sample_id']:r for r in read_sentence_manifest(a.manifest)}
    result={}
    with torch.inference_mode():
        for split in ('val','test'):
            eager=[json.loads(line) for line in (a.predictions_root/split/'predictions.jsonl').read_text().splitlines()]
            rows=[]
            for row in eager:
                if row.get('input_status')=='qa_rejected':
                    if row['predicted_glosses']!=[]:raise ValueError('QA rejection must return empty prediction')
                    rows.append(row)
                    continue
                r=lookup[row['sample_id']];path=feature_path_for(a.manifest,r)
                receipt=feature_receipt(a.manifest,r)
                if file_sha256(path)!=receipt['feature_sha256']:raise ValueError('changed feature')
                with np.load(path,allow_pickle=False) as z:x=torch.from_numpy(z['features'].copy()).unsqueeze(0)
                lengths=torch.tensor([receipt['frames']]);logits=script(x,lengths)
                prediction=decode_glosses(logits,lengths,ids)[0]
                if prediction!=row['predicted_glosses']:raise ValueError(f"export differs on real {row['sample_id']}")
                rows.append({**row,'predicted_glosses':prediction})
            result[split]={'identical_gloss_arrays':True,'sentences':len(rows),'quality_scopes':quality_scopes(rows,list(mapping))}
    write_json(a.output,{'status':'completed','export_sha256':file_sha256(a.package/'model-scripted.pt'),
                         'manifest_sha256':file_sha256(a.manifest),'splits':result})

if __name__=='__main__':main()
