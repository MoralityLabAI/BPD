"""Derive a Dory recurrent-layer reader for the semantic prefix pairs."""
from pathlib import Path
import hashlib
import json
root=Path(__file__).resolve().parent
source=root/'q4_breadth_probe.cpp'; text=source.read_text(encoding='utf8')
old='{"l_out-25", "l_out-45", "l_out-55", "l_out-65", "l_out-85", "l_out-95"}'
new='{"l_out-16", "l_out-28", "l_out-40", "l_out-56", "l_out-68", "l_out-80"}'
if text.count(old)!=1: raise ValueError('unexpected reader roster')
text=text.replace(old,new)
out=root/'q4_semantic_probe.cpp'; out.write_text(text,encoding='utf8',newline='\n')
print(json.dumps({'probe_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),
                  'sites':['l_out-16','l_out-28','l_out-40','l_out-56','l_out-68','l_out-80']}))
