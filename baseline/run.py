"""Run, freeze and score the local gold-only baseline; reusable by members 3/4."""
import argparse
import collections
import csv
import datetime
import json
import statistics
import sys
import time
from pathlib import Path
from baseline.core import (ROOT, SCORING_VERSION, SYSTEM, answer_scores, call_model, config_id,
                           file_hash, object_hash, read_jsonl, render_messages, write_json)
from baseline.local_server import local_server

def evaluate(input_path, predictions_path, gold_path, output_dir):
    inputs=read_jsonl(input_path); gold={r['question_id']:r for r in read_jsonl(gold_path)}
    predictions=read_jsonl(predictions_path) if Path(predictions_path).exists() else []
    latest={r['variant_id']:r for r in predictions}
    seen=set(); scored=[]
    for row in inputs:
        vid=row['variant_id']; qid=row['question_id']
        if vid in seen: raise ValueError('Duplicate input variant')
        seen.add(vid)
        if qid not in gold: raise ValueError('Gold question missing')
        g=gold[qid]; result=dict(latest.get(vid,{})); ok=result.get('status')=='ok'
        if result and result.get('question_id')!=qid: raise ValueError('Prediction question mismatch')
        scores=answer_scores(result['answer_text'],g['answer']) if ok else dict(em=0.,f1=0.,precision=0.,recall=0.)
        final=result.get('final_paragraph_ids',[])
        complete=set(g['evidence_paragraph_ids']).issubset(final) if result else None
        scored.append(dict(result,question_id=qid,variant_id=vid,reference_answer=g['answer'],
                    type=g['type'],level=g['level'],status=result.get('status','missing'),
                    complete_support_retained=complete,**scores))
    # Missing and error predictions count as zero in full-denominator answer metrics.
    def aggregate(rows):
        success=[r for r in rows if r['status']=='ok']; n=len(rows)
        tokens=[r for r in success if isinstance(r.get('input_tokens'),int)]
        return {'expected':n,'successful':len(success),'errors_or_missing':n-len(success),
                'em':sum(r['em'] for r in rows)/n if n else 0,
                'f1':sum(r['f1'] for r in rows)/n if n else 0,
                'mean_input_tokens_success':statistics.mean(r['input_tokens'] for r in tokens) if tokens else None,
                'mean_output_tokens_success':statistics.mean(r['output_tokens'] for r in tokens) if tokens else None,
                'sum_input_tokens_success':sum(r['input_tokens'] for r in tokens),
                'sum_output_tokens_success':sum(r['output_tokens'] for r in tokens),
                'mean_latency_seconds_success':statistics.mean(r['elapsed_seconds'] for r in success) if success else None,
                'complete_support_retained':sum(r['complete_support_retained'] is True for r in rows)/n if n else None}
    summary=aggregate(scored)
    summary.update(scoring_version=SCORING_VERSION,input_sha256=file_hash(input_path),gold_sha256=file_hash(gold_path),
                   predictions_sha256=file_hash(predictions_path) if Path(predictions_path).exists() else None,
                   independent_questions=len({r['question_id'] for r in inputs}),
                   by_type={t:aggregate([r for r in scored if r['type']==t]) for t in sorted({r['type'] for r in scored})})
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    write_json(output_dir/'summary.json',summary)
    with (output_dir/'scored_predictions.jsonl').open('w',encoding='utf-8') as f:
        for row in scored: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    fields=['question_id','variant_id','noise_count','initial_position','method','answer_text','reference_answer',
            'em','f1','input_tokens','output_tokens','elapsed_seconds','status','type','complete_support_retained']
    with (output_dir/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(scored)
    return summary

def run(args):
    config=json.loads(args.config.read_text(encoding='utf-8')); cid=config_id(config)
    rows=read_jsonl(args.input)
    if args.limit: rows=rows[:args.limit]
    if not rows: raise ValueError('Empty input')
    if len({r['variant_id'] for r in rows})!=len(rows): raise ValueError('Duplicate input variant')
    for row in rows: render_messages(row)
    if args.split=='study_test':
        frozen=json.loads((ROOT/'configs/frozen.json').read_text(encoding='utf-8'))
        if frozen['config_id']!=cid: raise ValueError('Test configuration differs from frozen development configuration')
        if frozen['runtime_executable_sha256']!=file_hash(ROOT/config['runtime']['executable']):
            raise ValueError('Test runtime executable differs from frozen development runtime')
        if args.method=='concat' and any(len(r['paragraphs'])!=2+r['noise_count'] for r in rows):
            raise ValueError('Concat must preserve every candidate paragraph')
    if args.method=='top_k' and (not args.k or any(len(r['paragraphs'])>args.k for r in rows)):
        raise ValueError('top_k inputs must already be selected by member 4; supply --k')
    if args.method!='top_k' and args.k: raise ValueError('--k applies only to top_k')
    args.out.mkdir(parents=True,exist_ok=True)
    identity={'config_id':cid,'split':args.split,'method':args.method,'k':args.k,
              'input_sha256':file_hash(args.input),'selected_variants':[r['variant_id'] for r in rows]}
    state_path=args.out/'run_manifest.json'
    if state_path.exists():
        state=json.loads(state_path.read_text(encoding='utf-8'))
        if state['identity']!=identity: raise ValueError('Run directory already belongs to a different input/configuration')
    else:
        write_json(state_path,{'identity':identity,'config':config,'system_prompt':SYSTEM,
                   'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'data_version':'1.0.0',
                   'script_sha256':file_hash(__file__)})
    selected=args.out/'inputs.jsonl'
    if not selected.exists():
        selected.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    path=args.out/'predictions.jsonl'
    existing={r['variant_id']:r for r in read_jsonl(path)} if path.exists() else {}
    todo=[r for r in rows if existing.get(r['variant_id'],{}).get('status')!='ok']
    if todo:
        with local_server(config,args.out) as url, path.open('a',encoding='utf-8') as f:
            for index,row in enumerate(todo,1):
                record={'question_id':row['question_id'],'variant_id':row['variant_id'],'data_version':'1.0.0',
                        'config_id':cid,'noise_count':row['noise_count'],'initial_position':row['position'],
                        'method':args.method,'k':args.k,'model':config['model'],
                        'final_paragraph_ids':[p['paragraph_id'] for p in row['paragraphs']],
                        'preprocess_ms':None,'em':None,'f1':None,'complete_support_retained':None,
                        'answer_text':None,'input_tokens':None,'output_tokens':None,'status':'error','error':None}
                try:
                    result,cached=call_model(row,config,url,ROOT/'cache')
                    usage=result['response']['usage']
                    record.update(answer_text=result['answer_text'],input_tokens=usage['prompt_tokens'],
                                  output_tokens=usage['completion_tokens'],status='ok',cache_hit=cached,
                                  elapsed_seconds=result['elapsed_seconds'],request_hash=result['request_hash'],
                                  finish_reason=result['response']['choices'][0]['finish_reason'],
                                  response_model=result['response'].get('model'),response_id=result['response'].get('id'),
                                  completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
                except Exception as exc:
                    record['error']=type(exc).__name__+': '+str(exc)[:500]
                f.write(json.dumps(record,ensure_ascii=False)+'\n'); f.flush()
                print(f"{index}/{len(todo)} {row['question_id']} {record['status']} tokens={record['input_tokens']}/{record['output_tokens']}",flush=True)
                if record['status']=='error':
                    print(record['error'],flush=True)
                    # Stop on infrastructure failures; don't produce 200 failed requests.
                    if index<=2: break
    if args.gold:
        summary=evaluate(selected,path,args.gold,args.out)
        print(json.dumps(summary,indent=2),flush=True)

def freeze(args):
    config=json.loads(args.config.read_text(encoding='utf-8'))
    report=json.loads((args.dev_run/'summary.json').read_text(encoding='utf-8'))
    manifest=json.loads((args.dev_run/'run_manifest.json').read_text(encoding='utf-8'))
    if manifest['identity']['split']!='study_dev' or report['successful']<10 or report['errors_or_missing']:
        raise ValueError('At least 10 actual successful development predictions with no errors required')
    if manifest['identity']['config_id']!=config_id(config): raise ValueError('Development configuration mismatch')
    frozen={'config_id':config_id(config),'config':config,'system_prompt':SYSTEM,
            'frozen_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'development_summary_sha256':file_hash(args.dev_run/'summary.json'),
            'development_predictions_sha256':file_hash(args.dev_run/'predictions.jsonl'),
            'development_questions':report['expected'],'scoring_version':SCORING_VERSION,
            'runtime_executable_sha256':file_hash(ROOT/config['runtime']['executable']),
            'note':'Selected before running the formal test set; no tuning on test labels.'}
    dest=ROOT/'configs/frozen.json'
    if dest.exists() and json.loads(dest.read_text(encoding='utf-8'))['config_id']!=frozen['config_id']:
        raise ValueError('A different configuration is already frozen; use a new experiment package')
    if not dest.exists(): write_json(dest,frozen)
    print('Frozen configuration:',frozen['config_id'])

def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='command',required=True)
    r=sub.add_parser('run')
    r.add_argument('--input',type=Path,required=True); r.add_argument('--gold',type=Path)
    r.add_argument('--split',choices=['study_dev','study_test'],required=True)
    r.add_argument('--out',type=Path,required=True); r.add_argument('--limit',type=int)
    r.add_argument('--config',type=Path,default=ROOT/'configs/local_qwen3_4b.json')
    r.add_argument('--method',choices=['concat','rank_all','top_k'],default='concat'); r.add_argument('--k',type=int)
    r.set_defaults(func=run)
    z=sub.add_parser('freeze'); z.add_argument('--dev-run',type=Path,required=True)
    z.add_argument('--config',type=Path,default=ROOT/'configs/local_qwen3_4b.json'); z.set_defaults(func=freeze)
    e=sub.add_parser('evaluate')
    e.add_argument('--input',type=Path,required=True); e.add_argument('--predictions',type=Path,required=True)
    e.add_argument('--gold',type=Path,required=True); e.add_argument('--out',type=Path,required=True)
    e.set_defaults(func=lambda a:print(json.dumps(evaluate(a.input,a.predictions,a.gold,a.out),indent=2)))
    args=parser.parse_args(); args.func(args)

if __name__=='__main__': main()
