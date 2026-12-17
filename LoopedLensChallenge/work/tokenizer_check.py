"""Compare the official client tokenizer and the pinned native tokenizer on public inputs."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from transformers import AutoTokenizer
from tokenizers import Tokenizer

old=Path(sys.argv[1])
snapshot=Path.home()/".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
tf=AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini",local_files_only=True)
native=Tokenizer.from_file(str(snapshot/"tokenizer.json"))
counts=Counter()
result=[]
for split,bank in (("practice",old/"work/starter/.leaderboard/data/practice/inputs"),
                   ("development",old/"work/diagnostics/development/inputs")):
    for line in (bank/"questions.jsonl").read_bytes().splitlines():
        r=json.loads(line)
        a=tf(r["model_input"],add_special_tokens=False)["input_ids"]
        b=native.encode(r["model_input"],add_special_tokens=False).ids
        pos=r["read_position"]
        assert a==b and pos==len(a)-1
        value=tf.decode([a[pos]]) or tf.convert_ids_to_tokens(a[pos])
        assert value==r["read_token"]
        result.append(dict(id=r["id"],split=split,length=len(a),read_position=pos,
                           ids_sha256=hashlib.sha256(json.dumps(a,separators=(",",":")).encode()).hexdigest()))
        counts[split]+=1
assert counts=={"practice":10,"development":72}
out=Path(__file__).resolve().parents[1]/"outputs/tokenizer-parity.json"
out.write_text(json.dumps(dict(snapshot=snapshot.name,tokenizer_sha256=hashlib.sha256((snapshot/"tokenizer.json").read_bytes()).hexdigest(),
    compared="complete client IDs versus pinned native tokenizer; read token and final position checked on every row",
    counts=counts,rows=result),indent=2)+"\n",encoding="utf-8")
print(dict(counts))
