"""Safe prompt rendering example. Does not load gold or invoke any model API."""
import argparse
from pathlib import Path
from common import ROOT, read_jsonl

def render_prompt(record):
    context='\n\n'.join(f"[{p['paragraph_id']}] {p['title']}\n{p['text']}" for p in record['paragraphs'])
    return ('Answer the question using the reference passages. If the information is insufficient, '
            'answer "Cannot determine". Output only a short answer.\n\n'
            f"Question: {record['question']}\n\nReference passages:\n{context}\n\nAnswer:")

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'data/model/study_dev_d0.jsonl')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(render_prompt(read_jsonl(a.input)[0]),encoding='utf-8')
    print('Wrote first-question prompt; no model call made.')
