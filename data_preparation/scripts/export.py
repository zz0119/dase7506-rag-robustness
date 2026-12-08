"""Export neutral model records from precomputed order indices without reading gold."""
import argparse
from pathlib import Path
from common import ROOT, read_jsonl, write_jsonl

def export(root, split, noise_count, position):
    catalogs={q['question_id']:q for q in read_jsonl(root/f'data/catalog/{split}.jsonl')}
    for v in read_jsonl(root/f'data/variants/{split}.jsonl'):
        if v['noise_count'] != noise_count or v['position'] != position:
            continue
        q=catalogs[v['question_id']]
        ps={p['paragraph_id']:p for p in q['paragraphs']}
        yield {'variant_id':v['variant_id'],'question_id':q['question_id'], 'question':q['question'],
               'noise_count':noise_count,'position':position,'paragraphs':[ps[i] for i in v['paragraph_ids']]}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--split',choices=['study_dev','study_test'],default='study_test')
    p.add_argument('--noise',type=int,choices=[0,2,4,6],required=True)
    p.add_argument('--position',choices=['begin','middle','end'],default='begin')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.noise==0 and a.position!='begin':
        p.error('d0 has one canonical begin order; equivalent positions are not duplicated')
    rows=list(export(a.root,a.split,a.noise,a.position))
    write_jsonl(a.out,rows)
    print(f'Exported {len(rows)} model records to {a.out}')
