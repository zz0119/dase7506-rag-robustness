"""Dependency-free, deterministic helpers. Python 3.10+."""
import hashlib
import json
import re
import string
import unicodedata
from pathlib import Path

SEED = 20261203
COUNTS = (0, 2, 4, 6)
VERSION = '1.0.0'
ROOT = Path(__file__).resolve().parents[1]

def digest(data):
    return hashlib.sha256(data).hexdigest()

def key(*values):
    return digest(json.dumps(values, ensure_ascii=False).encode('utf-8'))

def normalize(text):
    text = unicodedata.normalize('NFKC', text).lower()
    text = ''.join(c for c in text if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())

def answer_in(answer, text):
    a, t = normalize(answer), normalize(text)
    return bool(a) and (' ' + a + ' ') in (' ' + t + ' ')

def noise_filter_answers(answer, support_titles):
    """Conservative aliases: support title (without disambiguator) contained in answer."""
    values = [answer]
    for title in support_titles:
        alias = re.sub(r'\s*\([^)]*\)', '', title).strip()
        if len(normalize(alias)) >= 3 and answer_in(alias, answer):
            if normalize(alias) not in {normalize(v) for v in values}:
                values.append(alias)
    return values

def text_of(sentences):
    return ' '.join(s.strip() for s in sentences if s.strip())

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)+'\n', encoding='utf-8', newline='\n')

def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(',', ':'))+'\n' for r in rows), encoding='utf-8', newline='\n')

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]

def arrange(evidence, noise, position):
    if position == 'begin':
        return evidence + noise
    if position == 'middle':
        m = len(noise)//2
        return noise[:m] + evidence + noise[m:]
    if position == 'end':
        return noise + evidence
    raise ValueError(position)
