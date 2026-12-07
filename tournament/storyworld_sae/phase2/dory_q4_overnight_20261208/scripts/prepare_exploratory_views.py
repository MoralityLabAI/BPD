"""Create final-answer prompts for the adaptive unseen-library panel."""
import hashlib,json
from pathlib import Path
import prepare_final_views as base

root=Path(__file__).resolve().parent
source=root.parent/'outputs/q4-boolean-exploratory-roots'
out=root.parent/'outputs/q4-boolean-exploratory-views'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
base.SOURCE=source
base.OUT=out
base.main()
path=out/'registration.json'
spec=json.loads(path.read_text())
spec.update({'scope':'Eight distinct canonical libraries, from the same simplified Boolean grammar. Adaptive exploratory development selected after earlier results; not a sealed final evaluation.',
 'probe_source_sha256':sha(root/'q4_semantic_probe.cpp'),
 'probe_binary_sha256':sha(root/'q4_semantic_probe'),
 'capture_runner_sha256':sha(root/'capture_exploratory_views.py'),
 'generator_sha256':sha(Path(__file__)),
 'shared_generator_sha256':sha(root/'prepare_final_views.py')})
path.write_text(json.dumps(spec,indent=2)+'\n')
print('Registered distinct-root exploratory captures.')
