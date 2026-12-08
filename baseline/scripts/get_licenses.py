import sys, urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline.core import ROOT, write_json, file_hash
urls={
 'Qwen_APACHE_LICENSE.txt':'https://huggingface.co/Qwen/Qwen3-4B-GGUF/raw/bc640142c66e1fdd12af0bd68f40445458f3869b/LICENSE',
 'llama_cpp_MIT_LICENSE.txt':'https://raw.githubusercontent.com/ggml-org/llama.cpp/b12973/LICENSE',
 'Qwen_MODEL_CARD.md':'https://huggingface.co/Qwen/Qwen3-4B-GGUF/raw/bc640142c66e1fdd12af0bd68f40445458f3869b/README.md',
}
out=ROOT/'licenses'; out.mkdir(exist_ok=True)
metadata={}
for name,url in urls.items():
    data=urllib.request.urlopen(url,timeout=30).read()
    (out/name).write_bytes(data)
    metadata[name]={'url':url,'sha256':file_hash(out/name)}
write_json(out/'sources.json',metadata)
print('Official model/runtime licenses saved')
