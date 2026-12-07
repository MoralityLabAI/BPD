"""Record the context expansion prompted by the preserved tokenizer preflight."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent.parent
out=root/'outputs/q4-datagoblin-more'
path=out/'registration.json'
spec=json.loads(path.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
assert not (out/'native.jsonl').exists(), 'capture has already begun'
assert (out/'vocab-preflight.json').exists()
old={k:spec[k] for k in ('probe_source_sha256','probe_binary_sha256','capture_runner_sha256')}
spec['context_amendment']={'reason':'Three prompts exceeded the original 512-token context; retain all roots and verify reader parity before capture.',
 'original_registration_hashes':old,'preflight_sha256':sha(out/'vocab-preflight.json'),
 'context_tokens':1024,'microbatch_tokens':512,
 'limitation':'Long prompts use chunked prefill; no equivalence to unchunked prefill is asserted.'}
spec['probe_source_sha256']=sha(root/'work/q4_more_1024_probe.cpp')
spec['probe_binary_sha256']=sha(root/'work/q4_more_1024_probe')
spec['capture_runner_sha256']=sha(root/'work/capture_more_datagoblin.py')
path.write_text(json.dumps(spec,indent=2)+'\n')
print('Registered 1024-context reader and preserved original hashes.')
