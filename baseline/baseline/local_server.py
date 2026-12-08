import contextlib
import json
import subprocess
import time
import urllib.request
import urllib.error
from .core import ROOT, file_hash, write_json

@contextlib.contextmanager
def local_server(config, log_dir):
    executable=ROOT/config['runtime']['executable']
    model=ROOT/config['model_file']
    if not executable.is_file() or not model.is_file(): raise RuntimeError('Run scripts/setup_local.py first')
    if file_hash(model)!=config['model_sha256']: raise ValueError('Model hash mismatch')
    port=config['runtime']['port']; base=f'http://127.0.0.1:{port}'
    args=[str(executable),'-m',str(model),'--alias',config['model'],
          '--host','127.0.0.1','--port',str(port),'-c',str(config['runtime']['context_size']),
          '-t',str(config['runtime']['threads']),'-tb',str(config['runtime']['threads_batch']),
          '-ngl','0','--parallel','1','--jinja','--chat-template-kwargs','{"enable_thinking":false}',
          '--reasoning-budget','0','--no-context-shift','--no-cache-prompt','--no-warmup']
    log_dir.mkdir(parents=True,exist_ok=True)
    write_json(log_dir/'server_command.json',{'argv':args,'executable_sha256':file_hash(executable)})
    process=None
    with (log_dir/'server.log').open('a',encoding='utf-8') as output:
        try:
            process=subprocess.Popen(args,stdout=output,stderr=output,stdin=subprocess.DEVNULL,
                         creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            deadline=time.monotonic()+180
            while time.monotonic()<deadline:
                if process.poll() is not None: raise RuntimeError('Local server exited; inspect '+str(log_dir/'server.log'))
                try:
                    with opener.open(base+'/health',timeout=2) as response:
                        if json.load(response).get('status')=='ok': break
                except urllib.error.URLError as exc:
                    if getattr(exc.reason,'winerror',None)==10013:
                        raise PermissionError('Localhost is blocked by the execution sandbox; run with local-network access.') from exc
                    time.sleep(1)
                except Exception: time.sleep(1)
            else: raise TimeoutError('Model load timeout')
            # Verify server identity, not just whether a different process owns the port.
            with opener.open(base+'/v1/models',timeout=5) as response:
                models=json.load(response)
            if config['model'] not in [x['id'] for x in models['data']]: raise ValueError('Unexpected local model')
            write_json(log_dir/'server_models.json',models)
            yield base
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                try: process.wait(timeout=15)
                except subprocess.TimeoutExpired: process.kill(); process.wait(timeout=5)
