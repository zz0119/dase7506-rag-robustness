"""Download pinned public model/runtime into this package; no paid API."""
import hashlib, json, time, urllib.request, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = [
    {'path': 'runtime/llama-b12973-bin-win-cpu-x64.zip',
     'url': 'https://github.com/ggml-org/llama.cpp/releases/download/b12973/llama-b12973-bin-win-cpu-x64.zip',
     'sha256': '617e10f8d9ad0029660fa2507c330e2141f98fb29c8712af6f4e4af7a2b3785f', 'size':25598826},
    {'path': 'models/Qwen3-4B-Q4_K_M.gguf',
     'url': 'https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf',
     'sha256': '7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5', 'size':2497280256},
]

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
    return h.hexdigest()

def download(asset):
    dest=ROOT/asset['path']; dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if digest(dest)!=asset['sha256']: raise ValueError('Existing asset hash mismatch: '+str(dest))
        print('Verified',dest.name,flush=True); return dest
    part=dest.with_suffix(dest.suffix+'.part')
    for attempt in range(8):
        offset=part.stat().st_size if part.exists() else 0
        if offset==asset['size']: break
        headers={'User-Agent':'DASE7506-local-baseline'}
        if offset: headers['Range']=f'bytes={offset}-'
        try:
            with urllib.request.urlopen(urllib.request.Request(asset['url'],headers=headers),timeout=60) as response:
                if offset and response.status!=206: offset=0
                if offset and not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                    raise ValueError('Invalid resume range')
                last=time.monotonic()
                with part.open('ab' if offset else 'wb') as f:
                    while chunk:=response.read(1024*1024):
                        f.write(chunk); offset+=len(chunk)
                        if time.monotonic()-last>20:
                            print(dest.name,round(offset/asset['size']*100,1),'percent',flush=True); last=time.monotonic()
            if offset==asset['size']: break
        except Exception as exc:
            print(type(exc).__name__,str(exc)[:150], 'retry',attempt+1,flush=True)
            time.sleep(min(attempt+1,5))
    if not part.exists() or part.stat().st_size!=asset['size']: raise RuntimeError('Incomplete download')
    if digest(part)!=asset['sha256']: raise ValueError('Download SHA256 mismatch')
    part.replace(dest); print('Verified',dest.name,flush=True); return dest

if __name__=='__main__':
    for a in ASSETS:
        path=download(a)
        if path.suffix=='.zip':
            target=ROOT/'runtime/llama-b12973'; target.mkdir(parents=True,exist_ok=True)
            with zipfile.ZipFile(path) as z:
                for name in z.namelist():
                    if not (target/name).resolve().is_relative_to(target.resolve()): raise ValueError('Unsafe zip path')
                z.extractall(target)
    (ROOT/'asset_manifest.json').write_text(json.dumps({'model_repository':'Qwen/Qwen3-4B-GGUF','model_revision':'bc640142c66e1fdd12af0bd68f40445458f3869b','runtime_release':'b12973','assets':ASSETS},indent=2)+'\n',encoding='utf-8')
    print('Local assets ready',flush=True)
