"""Prepare the same root-wise report for the derivative-free pilot."""
from pathlib import Path
root=Path(__file__).resolve().parent
code=(root/'summarize_extra_q8k_crossfit.py').read_text(encoding='utf8')
changes=[
 ("out=root/'q4-extra-gym-crossfit'; src=root/'q4-datagoblin-extra'","out=root/'q4-extra-derivative-free'; src=root/'q4-datagoblin-extra'; foldpath=root/'q4-extra-gym-crossfit/folds.json'"),
 ("reg=json.loads((out/'registration.json').read_text()); link=json.loads((out/'capture-link.json').read_text()); full=json.loads((out/'summary.json').read_text())",
  "reg=json.loads((out/'registration.json').read_text()); link={'fit_captures_sha256':reg['fit_captures_sha256']}; full=json.loads((out/'summary.json').read_text())\nfeas=json.loads((out/'feasibility.json').read_text()); binding=json.loads((out/'feasibility-link.json').read_text())\nif feas['status']!='passed' or sha(out/'feasibility.json')!=binding['feasibility_sha256'] or sha(out/'registration.json')!=binding['registration_sha256']: raise ValueError('feasibility provenance changed')"),
 ("sha(out/'folds.json')!=reg['folds_sha256']","sha(foldpath)!=reg['folds_sha256']"),
 ("folds=json.loads((out/'folds.json').read_text())['folds']","folds=json.loads(foldpath.read_text())['folds']"),
 ("'# Extra-gym exploratory Q8_K cross-fit'","'# Extra-gym derivative-free Q8_K cross-fit'"),
 ("'limitations':'Post-selection development, only 15 roots and overlapping training folds.",
  "'limitations':'Adaptive derivative-free pilot after the STE site gate failed; post-selection development, only 15 roots and overlapping training folds.")]
for old,new in changes:
    if code.count(old)!=1: raise ValueError('unexpected report source: '+old)
    code=code.replace(old,new)
(root/'summarize_extra_derivative_free.py').write_text(code,encoding='utf8',newline='\n')
print('Prepared derivative-free root-wise report.')
