import collections
import hashlib
import json
import re
import string
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = ('Answer the question using only the reference passages. '
          'If the passages do not provide enough information, answer "Cannot determine". '
          'Return only the short answer, without explanation, citations, or an answer prefix.')
SCORING_VERSION = 'hotpot-answer-v1-exact-original-normalization'

def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'))

def object_hash(obj):
    return hashlib.sha256(canonical(obj).encode('utf-8')).hexdigest()

def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    tmp.replace(path)

def normalize_answer(value):
    # Match the HotpotQA reference exactly: notably NO NFKC and no alias expansion.
    value = ''.join(c for c in value.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', value).split())

def answer_scores(prediction, truth):
    a, b = normalize_answer(prediction), normalize_answer(truth)
    em = float(a == b)
    if (a in ('yes','no','noanswer') or b in ('yes','no','noanswer')) and a != b:
        return {'em':em,'f1':0.0,'precision':0.0,'recall':0.0}
    at, bt = a.split(), b.split()
    overlap = sum((collections.Counter(at) & collections.Counter(bt)).values())
    precision = overlap/len(at) if at else 0.0
    recall = overlap/len(bt) if bt else 0.0
    return {'em':em,'f1':2*precision*recall/(precision+recall) if overlap else 0.0,
            'precision':precision,'recall':recall}

def validate_input(record):
    if not isinstance(record.get('question'),str) or not record['question'].strip():
        raise ValueError('Missing question')
    if record.get('noise_count') not in (0,2,4,6) or record.get('position') not in ('begin','middle','end'):
        raise ValueError('Invalid experimental condition')
    if not record.get('question_id') or not record.get('variant_id'): raise ValueError('Missing identifiers')
    ids=[]
    for para in record.get('paragraphs',[]):
        if set(para) != {'paragraph_id','title','text'}: raise ValueError('Paragraph fields not whitelisted')
        if not all(isinstance(para[k],str) and para[k].strip() for k in para): raise ValueError('Invalid paragraph')
        ids.append(para['paragraph_id'])
    if not ids or len(ids)!=len(set(ids)): raise ValueError('Missing or duplicate paragraph IDs')

def render_messages(record):
    validate_input(record)
    # Explicit construction: never serialize record metadata, gold, or source annotations.
    passages='\n\n'.join(f"[{p['paragraph_id']}] {p['title']}\n{p['text']}" for p in record['paragraphs'])
    return [{'role':'system','content':SYSTEM},
            {'role':'user','content':f"Question: {record['question']}\n\nReference passages:\n{passages}\n\nAnswer:"}]

def request_payload(record, config):
    return dict(config['generation'], model=config['model'], messages=render_messages(record), stream=False,
                chat_template_kwargs={'enable_thinking':False}, cache_prompt=False)

def config_id(config):
    return object_hash({'config':config,'system_prompt':SYSTEM,'prompt_version':'question-passages-short-answer-v1',
                        'scoring':SCORING_VERSION})

def post_json(url, value, timeout=600):
    request=urllib.request.Request(url,data=json.dumps(value).encode('utf-8'),headers={'Content-Type':'application/json'})
    # Bypass proxy settings for strictly local inference.
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request,timeout=timeout) as response:
        return json.load(response)

def call_model(record, config, base_url, cache_dir):
    payload=request_payload(record,config)
    key=object_hash({'payload':payload,'config_id':config_id(config)})
    cache_path=Path(cache_dir)/(key+'.json')
    if cache_path.exists():
        cached=json.loads(cache_path.read_text(encoding='utf-8'))
        if cached['request_hash']!=key: raise ValueError('Cache identity mismatch')
        return cached, True
    # Refuse overflow BEFORE generation. No context shifting, cropping or evidence truncation.
    rendered=post_json(base_url+'/apply-template',{'messages':payload['messages'],
                       'chat_template_kwargs':{'enable_thinking':False},'add_generation_prompt':True})
    prompt=rendered['prompt']
    count=len(post_json(base_url+'/tokenize',{'content':prompt,'add_special':False})['tokens'])
    if count+config['generation']['max_tokens']>config['runtime']['context_size']:
        raise ValueError('Prompt exceeds frozen context window; no truncation permitted')
    started=time.perf_counter()
    response=post_json(base_url+'/v1/chat/completions',payload)
    elapsed=time.perf_counter()-started
    choice=response['choices'][0]; message=choice['message']; content=message.get('content')
    if not isinstance(content,str) or not content.strip(): raise ValueError('Empty model answer')
    if message.get('reasoning_content') or '<think>' in content:
        raise ValueError('Unexpected thinking output with thinking disabled')
    usage=response.get('usage',{})
    if not all(isinstance(usage.get(k),int) and usage[k]>=0 for k in ['prompt_tokens','completion_tokens']):
        raise ValueError('Actual token usage unavailable')
    if choice.get('finish_reason')!='stop': raise ValueError('Non-stop finish reason: '+str(choice.get('finish_reason')))
    result={'request_hash':key,'messages':payload['messages'],'response':response,'answer_text':content.strip(),
            'elapsed_seconds':elapsed,'preflight_prompt_tokens':count}
    write_json(cache_path,result)
    return result,False
