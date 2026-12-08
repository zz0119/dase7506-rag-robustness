"""Check every shipped file against SHA256SUMS.json; no network or dependencies."""
import json
from common import ROOT,digest

if __name__=='__main__':
    sums=json.loads((ROOT/'SHA256SUMS.json').read_text(encoding='utf-8'))
    failures=[name for name,sha in sums.items() if not (ROOT/name).is_file() or digest((ROOT/name).read_bytes())!=sha]
    if failures:
        raise SystemExit('MISMATCH: '+', '.join(failures))
    print(f'PASS: {len(sums)} shipped files match SHA-256')
