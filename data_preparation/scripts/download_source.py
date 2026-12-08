"""Optional refresh of frozen HF source. Requires pyarrow==26.0.1; build needs stdlib only."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import urllib.request
from common import ROOT

REV='1908d6afbbead072334abe2965f91bd2709910ab'
SHA='c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6'
URL=f'https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/{REV}/distractor/validation-00000-of-00001.parquet'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-dir',type=Path,default=ROOT/'cache')
    p.add_argument('--out',type=Path,default=ROOT/'raw/hotpot_dev_distractor.canonical.json.gz')
    a=p.parse_args()
    import pyarrow.parquet as pq
    a.cache_dir.mkdir(parents=True,exist_ok=True)
    parquet=a.cache_dir/'hotpot_validation.parquet'
    if not parquet.exists():
        with urllib.request.urlopen(URL,timeout=90) as r:
            parquet.write_bytes(r.read())
    if hashlib.sha256(parquet.read_bytes()).hexdigest()!=SHA:
        raise RuntimeError('Source checksum mismatch. Remove cached file and retry; do not bypass this check.')
    rows=[]
    for r in pq.read_table(parquet).to_pylist():
        s,c=r['supporting_facts'],r['context']
        assert len(s['title'])==len(s['sent_id']) and len(c['title'])==len(c['sentences'])
        rows.append({'_id':r['id'],'question':r['question'],'answer':r['answer'],'type':r['type'],'level':r['level'],
                     'supporting_facts':[list(x) for x in zip(s['title'],s['sent_id'])],
                     'context':[list(x) for x in zip(c['title'],c['sentences'])]})
    assert len(rows)==7405
    payload=(json.dumps(rows,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()
    if hashlib.sha256(payload).hexdigest()!='674e6c8b4e8c7e020ddd59b9b9b801966c663ae170d4e177a214b8c8c6439e7e':
        raise RuntimeError('Canonical source checksum mismatch')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_bytes(gzip.compress(payload,mtime=0))
    print(f'Saved {len(rows)} canonical source records')

if __name__=='__main__':
    main()
