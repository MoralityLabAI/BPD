"""Derive a 1024-context reader retaining the 512-token prefill microbatch."""
from pathlib import Path
import hashlib
import json
root=Path(__file__).resolve().parent
source=root/'q4_breadth_probe.cpp'; text=source.read_text(encoding='utf8')
changes={
    'std::vector<llama_token> tokens(513);':'std::vector<llama_token> tokens(1025);',
    'batch > 512':'batch > 1024',
    'params.n_ctx = 512;':'params.n_ctx = 1024;',
    'params.n_ubatch = batch;':'params.n_ubatch = std::min(batch, 512);',
}
for old,new in changes.items():
    if text.count(old)!=1: raise ValueError('unexpected reader source: '+old)
    text=text.replace(old,new)
out=root/'q4_more_1024_probe.cpp'; out.write_text(text,encoding='utf8',newline='\n')
print(json.dumps({'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'probe_sha256':hashlib.sha256(out.read_bytes()).hexdigest()}))
