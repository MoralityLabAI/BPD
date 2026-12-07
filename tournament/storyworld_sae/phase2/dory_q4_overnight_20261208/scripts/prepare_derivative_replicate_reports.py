"""Prepare identical root-wise reports for the fixed optimizer-seed replicates."""
from pathlib import Path
root=Path(__file__).resolve().parent
code=(root/'summarize_extra_derivative_free.py').read_text(encoding='utf8')
changes=[
 ("from pathlib import Path","from pathlib import Path\nimport sys"),
 ("out=root/'q4-extra-derivative-free'; src=root/'q4-datagoblin-extra'; foldpath=root/'q4-extra-gym-crossfit/folds.json'",
  "seed=sys.argv[1]\nif seed not in ('183901','183902','183903'): raise ValueError('unregistered seed')\nbase=root/'q4-extra-derivative-free'; out=root/('q4-extra-derivative-rep-'+seed); src=root/'q4-datagoblin-extra'; foldpath=root/'q4-extra-gym-crossfit/folds.json'"),
 ("feas=json.loads((out/'feasibility.json').read_text()); binding=json.loads((out/'feasibility-link.json').read_text())\nif feas['status']!='passed' or sha(out/'feasibility.json')!=binding['feasibility_sha256'] or sha(out/'registration.json')!=binding['registration_sha256']: raise ValueError('feasibility provenance changed')",
  "feas=json.loads((base/'feasibility.json').read_text()); binding=json.loads((base/'feasibility-link.json').read_text())\nif feas['status']!='passed' or sha(base/'feasibility.json')!=binding['feasibility_sha256'] or sha(base/'registration.json')!=binding['registration_sha256'] or reg['base_feasibility_sha256']!=binding['feasibility_sha256'] or int(seed)!=reg['seed']: raise ValueError('feasibility or seed provenance changed')"),
 ("'# Extra-gym derivative-free Q8_K cross-fit'","'# Extra-gym derivative-free Q8_K seed replication'")]
for a,b in changes:
    if code.count(a)!=1: raise ValueError('unexpected report source: '+a)
    code=code.replace(a,b)
(root/'summarize_extra_derivative_replicate.py').write_text(code,encoding='utf8',newline='\n')
print('Prepared fixed-seed reports.')
