"""Prepare reports for the mixed-backend folds without altering the original results."""
from pathlib import Path
root=Path(__file__).resolve().parent
def derive(src,dst,changes):
    code=(root/src).read_text(encoding='utf8')
    for a,b in changes:
        if code.count(a)!=1: raise ValueError(f'unexpected source text: {src}: {a}')
        code=code.replace(a,b)
    (root/dst).write_text(code,encoding='utf8',newline='\n')
derive('summarize_multigym_crossfit.py','summarize_multigym_crossfit_cpu.py',[
 ("'outputs/q4-more-gym-crossfit'","'outputs/q4-more-gym-crossfit-cpu'")])
derive('partial_conditional_cpu.py','full_conditional_cpu.py',[
 ("CROSS=OUTPUTS/'q4-more-gym-crossfit'","CROSS=OUTPUTS/'q4-more-gym-crossfit-cpu'"),
 ("if not finished or finished!=list(range(len(finished))) or len(finished)>=len(folds): raise ValueError('expected incomplete fold prefix')",
  "if finished!=list(range(len(folds))): raise ValueError('all fixed folds must be complete')"),
 ("'scope':'Partial post-hoc exploratory readout, 18 fixed global answer tokens, no per-example target masking; the roster contains choices irrelevant to some families. The remaining folds are absent. Previously exposed roots; not a sealed final test.'",
  "'scope':'Post-hoc exploratory readout, 18 fixed global answer tokens, no per-example target masking; the roster contains choices irrelevant to some families. Previously exposed roots; not a sealed final test. Folds 0–2 used GPU, folds 3–4 CPU; backend and fold are confounded.'"),
 ("CROSS/'PARTIAL_CONDITIONAL.json'","CROSS/'CONDITIONAL.json'"),
 ("CROSS/'PARTIAL_CONDITIONAL.md'","CROSS/'CONDITIONAL.md'"),
 ("'# Partial fixed-roster cross-fit readout'","'# Fixed-roster cross-fit readout'"),
 ("Equal-root average for the completed subset:","Equal-root average across all folds:")])
print('Prepared mixed-backend reports.')
