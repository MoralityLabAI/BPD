"""Prepare, without running, a full-head/activation parity reader for Dory Q4."""
from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parent
source = Path(r'C:\Users\patri\Documents\Codex\2026-11-28\get-dor\work\dory_readout.cpp')
text = source.read_text(encoding='utf-8')
old = '''            for (int loop = 1; loop <= loops; ++loop) {
                readout.states["l_out-" + std::to_string(16 + 40 * loop - 1)] = {};
            }'''
new = '''            // Dory virtual graph indices, not Inkling physical visit identities.
            for (const auto *site : {"l_out-16", "l_out-28", "l_out-40", "result_norm"}) {
                readout.states[site] = {};
            }'''
if text.count(old) != 1:
    raise ValueError('unexpected capture roster source')
text = text.replace(old, new)
old = '{"options", options}, {"states", readout.states},'
new = '{"options", options}, {"states", readout.states}, {"full_logits", std::vector<float>(logits, logits + vocabulary_size)},'
if text.count(old) != 1:
    raise ValueError('unexpected full-head source')
text = text.replace(old, new)
out = root / 'q4_head_probe.cpp'
out.write_text(text, encoding='utf-8', newline='\n')
print(json.dumps({'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                  'probe_sha256': hashlib.sha256(out.read_bytes()).hexdigest(),
                  'sites': ['l_out-16', 'l_out-28', 'l_out-40', 'result_norm'],
                  'note': 'Prepared only; no native parity claim.'}, indent=2))
