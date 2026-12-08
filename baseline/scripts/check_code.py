import json, re, subprocess, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline.core import ROOT, write_json

if __name__=='__main__':
    cmd=[sys.executable,'-m','unittest','discover','-s','tests','-v']
    result=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
    text=result.stdout+result.stderr
    count=re.search(r'Ran (\d+) tests',text)
    write_json(ROOT/'reports/code_validation.json',{'command':cmd,'exit_code':result.returncode,
         'tests_run':int(count.group(1)) if count else None,'status':'PASS' if result.returncode==0 else 'FAIL',
         'output':text,'scope':'Offline behavioral tests, separate from actual model inference records.'})
    print(text)
    raise SystemExit(result.returncode)
