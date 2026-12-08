"""Package portable code/results; exclude downloaded assets and unused development tools."""
import json, sys, zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline.core import ROOT, write_json, file_hash

def included(path):
    rel=path.relative_to(ROOT)
    if any(x in {'__pycache__','vendor','models','runtime','cache'} for x in rel.parts): return False
    if path.name in {'SHA256SUMS.json','binding_probe.py'} or path.suffix in {'.pyc','.part','.tmp'}: return False
    return path.is_file()

if __name__=='__main__':
    report=json.loads((ROOT/'reports/member2_results.json').read_text(encoding='utf-8'))
    if report['status']!='COMPLETE': raise ValueError('Incomplete actual baseline')
    files=sorted(p for p in ROOT.rglob('*') if included(p))
    write_json(ROOT/'SHA256SUMS.json',{p.relative_to(ROOT).as_posix():file_hash(p) for p in files})
    files.append(ROOT/'SHA256SUMS.json')
    out=ROOT.parent/'output/member2_handoff_本地基线交接包.zip'; out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files: z.write(p,'member2_handoff/'+p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(out) as z:
        if z.testzip(): raise ValueError('Archive CRC failed')
    print('Packaged files:',len(files),'bytes:',out.stat().st_size)
