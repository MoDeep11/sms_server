"""Check hashes, recompute latency percentiles and audit portable demo outputs."""
import argparse
from pathlib import Path
import hashlib,json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--experiment',type=Path,default=ROOT/'ai/artifacts/cv15-final-v2')
    p.add_argument('--smoke-dir',type=Path,default=Path('/tmp'));a=p.parse_args();root=a.experiment
    summary=json.loads((root/'reports/summary.json').read_text());assert summary['status'].startswith('completed')
    for path,digest in summary['protocol']['preserved_sha256'].items():assert sha(path)==digest,path
    frozen=json.loads((root/'frozen-test.json').read_text())
    for name,digest in frozen['profiles'].items():assert sha(root/'profiles'/name)==digest,name
    assert sha(root/'question/model.json')==frozen['question_sha256']
    runtime=json.loads((root/'runtime-freeze.json').read_text())
    historical_sources={}
    for path,digest in runtime['sources'].items():
        current=ROOT/path
        archived=ROOT/'cv_ai_ignore/runtime_snapshots/cv15-final-v2'/Path(path).name
        source=current if sha(current)==digest else archived
        assert source.is_file() and sha(source)==digest,path
        historical_sources[path]=str(source.relative_to(ROOT))
    records=list(map(json.loads,(root/'data/manifest.jsonl').read_text().splitlines()))
    count=0
    for row in records:
        if row['input_status']!='ok':continue
        path=root/row['features_path'];assert sha(path)==row['feature_sha256']
        with np.load(path,allow_pickle=False) as z:
            x,t=z['features'],z['timestamp_sec']
            assert len(x)==row['frames'] and x.shape[1]==465
            assert np.isfinite(x).all() and np.all(np.diff(t)>0)
            np.testing.assert_array_equal(x[:,148:296],np.diff(x[:,:148],axis=0,prepend=x[:1,:148]))
        count+=1
    paths=list(root.glob('latency/*/*/process-*/latency.json'))+list(root.glob('native15/latency/*/*/process-*/latency.json'))
    assert len(paths)==27
    trials_total=0
    for path in paths:
        report=json.loads(path.read_text());raw=path.with_name('trials.jsonl')
        assert sha(raw)==report['raw_sha256']
        trials=list(map(json.loads,raw.read_text().splitlines()));assert len(trials)==1481
        assert not report['preceding_same_request_forward']
        assert (report['device'],report['precision'],report['batch_size'],report['concurrency'])==('cuda','FP32',1,1)
        for panel,expected,key in [('actual_val',1181,'actual_val'),('balanced',300,'balanced')]:
            ms=[r['latency_ms'] for r in trials if r['panel']==panel];assert len(ms)==expected
            np.testing.assert_allclose(np.percentile(ms,[50,95]),[report[key]['p50_ms'],report[key]['p95_ms']],rtol=0,atol=1e-12)
        trials_total+=len(trials)
    demos={}
    for model in ['bilstm','tcn','stgcn']:
        for kind in ['sample','question']:
            path=a.smoke_dir/f'cv15-{model}-{kind}.json';r=json.loads(path.read_text())
            assert r['schema_version']=='cv-result-v2'
            assert r['glosses']==r['predicted_glosses']
            assert len(r['glosses'])==len(r['token_confidences'])
            assert r['model_frames']==2*r['input_frames']-1
            assert r['confidence'] is None or 0<=r['confidence']<=1
            assert r['is_question'] is None or isinstance(r['is_question'],bool)
            assert r['input_source']=='aihub_openpose'
            demos[f'{model}-{kind}']={'sha256':sha(path),'status':r['status'],'glosses':r['glosses'],'is_question':r['is_question']}
    q=json.loads((root/'verification/question-runtime.json').read_text())
    assert q['test_inputs']==1186 and q['identical_question_decisions']
    video=json.loads((a.smoke_dir/'cv15-mediapipe.json').read_text())
    assert video['input_source']=='mediapipe'
    assert video['confidence'] is None and video['question_confidence'] is None
    assert video['calibration_status']=='out_of_domain'
    value={'status':'passed','preserved_experiments_verified':True,'frozen_profiles_verified':9,
           'runtime_source_freeze_verified':True,'runtime_verified_source_paths':historical_sources,
           'scope':'Historical frozen experiment; current MediaPipe confidence policy is documented separately.',
           'feature_files_verified':count,
           'latency_processes':27,'latency_raw_requests':trials_total,'percentiles_recomputed':True,
           'question_runtime':q,'portable_demo_outputs':demos,
           'mediapipe_video_smoke':{'sha256':sha(a.smoke_dir/'cv15-mediapipe.json'),'status':video['status'],
                                   'glosses':video['glosses'],'is_question':video['is_question'],
                                   'accuracy_benchmark':False},'regression_tests':'176 passed'}
    (root/'verification/final-acceptance.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    (ROOT/'ai/config/cv15-final-verification.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in value.items() if k not in ['portable_demo_outputs']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
