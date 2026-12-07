"""Derive a six-site Q4 reader from the qualified engineering probe."""
from pathlib import Path
import hashlib
import json
root=Path(__file__).resolve().parent
source=root/'q4_head_probe.cpp'
text=source.read_text(encoding='utf8')
old='{"l_out-16", "l_out-28", "l_out-40", "result_norm"}'
new='{"l_out-25", "l_out-45", "l_out-55", "l_out-65", "l_out-85", "l_out-95"}'
if text.count(old)!=1: raise ValueError('unexpected probe site roster')
text=text.replace(old,new)
old=', {"full_logits", std::vector<float>(logits, logits + vocabulary_size)}'
if text.count(old)!=1: raise ValueError('unexpected full head output')
text=text.replace(old,'')
out=root/'q4_breadth_probe.cpp'; out.write_text(text,encoding='utf8',newline='\n')
print(json.dumps({'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'breadth_probe_sha256':hashlib.sha256(out.read_bytes()).hexdigest()}))
