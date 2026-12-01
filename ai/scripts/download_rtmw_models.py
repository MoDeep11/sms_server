"""Explicit setup/verification of the exact RTMW extraction and R5 recognition bundle."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import urllib.parse
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def verify(path, expected):
    return path.is_file() and digest(path) == expected


def setup(*, download=False, local_model_dir=None, local_checkpoint=None):
    config = json.loads((ROOT/'ai/config/cv-deployment.json').read_text())
    assets = [dict(a, local=Path(local_model_dir)/a['name'] if local_model_dir else None)
              for a in config['extractor']['assets']]
    assets.append(dict(name='best.pt', path=config['checkpoint'], sha256=config['checkpoint_sha256'],
                       url=config['checkpoint_download_url'], archive=False,
                       local=Path(local_checkpoint) if local_checkpoint else None))
    for asset in assets:
        target = ROOT/asset['path']
        if verify(target,asset['sha256']):
            print(asset['name']+': verified')
            continue
        target.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            pending = Path(tmp)/asset['name']
            if asset['local'] is not None:
                if not verify(asset['local'],asset['sha256']):
                    raise ValueError('Local asset SHA256 mismatch: '+asset['name'])
                shutil.copyfile(asset['local'],pending)
            elif download:
                headers = {'User-Agent':'sms-rtmw-setup/1'}
                url=asset['url']
                token=os.environ.get('GITHUB_TOKEN') or os.environ.get('GH_TOKEN')
                if url.startswith('https://github.com/') and '/releases/download/' in url:
                    parts=urllib.parse.urlparse(url).path.strip('/').split('/')
                    owner,repo,_,_,tag,name=parts
                    info_url=f'https://api.github.com/repos/{owner}/{repo}/releases/tags/'+urllib.parse.quote(tag,safe='')
                    info_headers={'User-Agent':'sms-rtmw-setup/1','Accept':'application/vnd.github+json'}
                    if token:info_headers['Authorization']='Bearer '+token
                    with urllib.request.urlopen(urllib.request.Request(info_url,headers=info_headers),timeout=45) as response:
                        release=json.load(response)
                    matches=[a for a in release['assets'] if a['name']==name]
                    if len(matches)!=1:raise ValueError('Release checkpoint asset is missing')
                    url=matches[0]['url']
                if url.startswith('https://api.github.com/'):
                    headers['Accept']='application/octet-stream'
                    if token: headers['Authorization']='Bearer '+token
                request = urllib.request.Request(url,headers=headers)
                payload = Path(tmp)/'payload'
                with urllib.request.urlopen(request,timeout=120) as source,payload.open('wb') as output:
                    shutil.copyfileobj(source,output)
                if asset.get('archive'):
                    with zipfile.ZipFile(payload) as bundle:
                        models=[m for m in bundle.infolist() if m.filename.endswith('.onnx') and not m.is_dir()]
                        if len(models)!=1: raise ValueError('Expected exactly one ONNX in archive')
                        with bundle.open(models[0]) as source,pending.open('wb') as output:
                            shutil.copyfileobj(source,output)
                else: payload.rename(pending)
            else:
                raise FileNotFoundError('Missing/mismatched '+asset['name']+'; supply local sources or --download')
            if not verify(pending,asset['sha256']): raise ValueError('Downloaded asset SHA256 mismatch: '+asset['name'])
            pending.replace(target)
            print(asset['name']+': installed and verified')
    for field,sha_field in [('profile','profile_sha256'),('vocabulary','vocabulary_sha256')]:
        if not verify(ROOT/config[field],config[sha_field]): raise ValueError('Deployment metadata mismatch: '+field)
    print('RTMW-x + YOLOX-M + R5 TCN97 bundle verified')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--local-model-dir',type=Path)
    parser.add_argument('--local-checkpoint',type=Path)
    args=parser.parse_args()
    setup(download=args.download,local_model_dir=args.local_model_dir,local_checkpoint=args.local_checkpoint)
