"""Offline verification of the portable handoff archive contents."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline.core import ROOT, file_hash, read_jsonl, render_messages, config_id, answer_scores

def verify():
    if (ROOT/'SHA256SUMS.json').exists():
        sums=json.loads((ROOT/'SHA256SUMS.json').read_text(encoding='utf-8'))
        errors=[n for n,h in sums.items() if not (ROOT/n).is_file() or file_hash(ROOT/n)!=h]
        if errors: raise ValueError('Package hash mismatch: '+str(errors))
    frozen=json.loads((ROOT/'configs/frozen.json').read_text(encoding='utf-8'))
    config=json.loads((ROOT/'configs/local_qwen3_4b.json').read_text(encoding='utf-8'))
    assert frozen['config_id']==config_id(config)
    assert frozen['system_prompt']==render_messages(read_jsonl(ROOT/'data/model/study_dev_d0.jsonl')[0])[0]['content']
    for split,size,run in [('study_dev',50,'dev_final'),('study_test',200,'test_d0')]:
        inputs=read_jsonl(ROOT/f'data/model/{split}_d0.jsonl')
        gold={r['question_id']:r for r in read_jsonl(ROOT/f'data/gold/{split}.jsonl')}
        rows=read_jsonl(ROOT/f'results/{run}/scored_predictions.jsonl')
        assert len(inputs)==len(rows)==size
        assert len({r['question_id'] for r in inputs})==size
        by_id={r['question_id']:r for r in rows}
        for item in inputs:
            row=by_id[item['question_id']]
            assert row['status']=='ok' and row['config_id']==frozen['config_id']
            assert row['noise_count']==0 and row['initial_position']=='begin'
            assert row['final_paragraph_ids']==[p['paragraph_id'] for p in item['paragraphs']]
            metric=answer_scores(row['answer_text'],gold[item['question_id']]['answer'])
            assert metric['em']==row['em'] and abs(metric['f1']-row['f1'])<1e-12
            assert row['input_tokens']>0 and row['output_tokens']>0
    assert not set(r['question_id'] for r in read_jsonl(ROOT/'data/model/study_dev_d0.jsonl')) & set(gold)
    print('PASS: package hashes (if supplied), frozen configuration, 250 actual records, metrics, inputs and split isolation')

if __name__=='__main__': verify()
