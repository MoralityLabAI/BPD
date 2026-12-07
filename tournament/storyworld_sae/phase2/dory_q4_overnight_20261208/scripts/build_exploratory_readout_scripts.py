"""Derive isolated exploratory readout runners from the already-tested pipeline."""
from pathlib import Path

root=Path(__file__).resolve().parent
def derive(src,dst,replacements):
    text=(root/src).read_text(encoding='utf8')
    for old,new in replacements:
        if old not in text: raise ValueError(f'missing expected text: {src}: {old}')
        text=text.replace(old,new)
    (root/dst).write_text(text,encoding='utf8',newline='\n')

derive('capture_final_views.py','capture_exploratory_views.py',[
 ('q4-boolean-final-views','q4-boolean-exploratory-views'),
 ('Same training roots with final-answer prompts; no heldout or model competence claim.',
  'Distinct Boolean library identities, adaptive exploratory development panel; no sealed final evaluation or model competence claim.')])
derive('capture_final_views_supervised.sh','capture_exploratory_views_supervised.sh',[
 ('q4-boolean-final-views','q4-boolean-exploratory-views'),
 ('capture_final_views.py','capture_exploratory_views.py')])
derive('evaluate_normalized_views.py','evaluate_exploratory_views.py',[
 ('q4-boolean-final-views','q4-boolean-exploratory-views'),
 ('q4-boolean-normalized-unspoken-readout','q4-boolean-exploratory-readout'),
 ('Selection-exposed normalized lenses on alternate final-answer prompts from the same training roots. Intermediate labels are unspoken. Descriptive only; no held-out, causal, BF16-transfer or free-generation claim.',
  'Frozen normalized lenses on distinct canonical library identities from the same simplified grammar. Panel designed after earlier results; exploratory development only, not a sealed final evaluation. Intermediate labels are unspoken; no causal, BF16-transfer or free-generation claim.')])
derive('evaluate_normalized_views_supervised.sh','evaluate_exploratory_views_supervised.sh',[
 ('codex-dory-q4-normalized-unspoken','codex-dory-q4-exploratory-readout'),
 ('q4-boolean-normalized-unspoken-readout','q4-boolean-exploratory-readout'),
 ('evaluate_normalized_views.py','evaluate_exploratory_views.py')])
print('Derived isolated scripts.')
