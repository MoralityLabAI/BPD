"""Write a concise user-facing report from completed D:-based receipts."""
import json
from pathlib import Path

src=Path('D:/Codex/q4-balanced-boolean-agn02-20261208')
out=Path(__file__).resolve().parent.parent/'outputs/q4-balanced-boolean-agn02'
load=lambda p:json.loads((src/p).read_text())
reg=load('registration.json');audit=load('case-audit.json');canon=load('canonical-audit.json')
capture=load('capture-result.json');r=load('readout-result.json');parity=load('reader-parity.json')
if audit['status']!='passed' or canon['status']!='passed' or capture['status']!='complete' or r['status']!='complete' or parity['status']!='passed':raise ValueError('required stage incomplete')
lines=['# Balanced Q4 Boolean + AGN-02 pilot','',
       'Development-only observational readout on Dory Q4_K_M. Eight training and four development roots per family, four balanced prompt variants per root, and six repeated graph sites. Two prompt variants swap A/B positions. Roots—not prompt variants or sites—are the aggregation unit. The development split is selection-exposed after this report.','',
       '| Family | Raw head | Majority | Shared | Shared sham | Separate | Separate sham | Prompt only | Prompt sham |',
       '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
arms=r['arms'];families=r['families']
for family in families:
    scores=[arms[a]['by_family'][family]['equal_root_accuracy'] for a in ('raw','majority','shared_true','shared_sham','separate_true','separate_sham','prompt_only','prompt_only_sham')]
    lines.append('| '+family+' | '+' | '.join(f'{x:.1%}' for x in scores)+' |')
lines += ['', 'These are conditional A/B scores, not full-vocabulary free-generation accuracy. The raw-head baseline is the final prompt output head, repeated across sites; classifiers read captured intermediate activations and site. The prompt-only model is a hashed unigram/bigram baseline. Shared and separate probes have approximately matched total parameter counts. Shams flip all labels on half the training roots in each family; training and evaluation examples are otherwise matched.', '',
          '| Family | Shared option-order consistency | Shared both orders correct |', '| --- | ---: | ---: |']
for family in families:
    a=arms['shared_true']['by_family'][family]
    lines.append(f"| {family} | {a['semantic_option_order_consistency']:.1%} | {a['both_orders_correct']:.1%} |")
lines += ['', 'Consistency is the fraction of paired option orders with the same semantic prediction. A consistent wrong answer still counts as consistent.', '', '## Q4 vocabulary-facing residual lens', '']
path=src/'df-result.json'
if path.exists():
    d=load('df-result.json')
    if (src/'site-baseline-result.json').exists():
        raw=load('site-baseline-result.json')
        lines.append(f"- Unmodified same-site head, post-hoc: {raw['equal_root_accuracy']:.1%} equal-root A/B accuracy; family scores: "+', '.join(f"{f} {raw['by_family'][f]['accuracy']:.1%}" for f in families)+'.')
    for arm in ('forward','sham'):
        lines.append(f"- {arm}: {d['arms'][arm]['equal_root_accuracy']:.1%} equal-root A/B accuracy; family scores: "+', '.join(f"{f} {d['arms'][arm]['by_family'][f]['accuracy']:.1%}" for f in families)+'.')
    lines.append(f"- Maximum development residual norm: {max(d['max_dev_displacement'].values()):.6f} (bound 0.2).")
elif (src/'df-head-parity.json').exists() and load('df-head-parity.json')['status']!='passed':
    lines.append('Native CPU-head forward parity failed, so the derivative-free lens was not trained.')
elif (src/'df-feasibility.json').exists() and load('df-feasibility.json')['status']!='passed':
    lines.append('The native CPU-head parity passed, but training-only derivative-free feasibility failed, so the lens was not trained.')
else:lines.append('This arm has not completed; consult the D: receipts for its status.')
lines += ['', '## Cross-family adaptation', '']
if (src/'transfer-result.json').exists():
    tr=load('transfer-result.json')
    lines += ['| Source → target | Target only | Source true labels | Source shuffled labels |',
              '| --- | ---: | ---: | ---: |']
    for _,d in tr['directions'].items():
        vals=[d['arms'][a]['equal_root_accuracy'] for a in ('target_only','source_true','source_sham')]
        lines.append('| '+d['source_family']+' → '+d['target_family']+' | '+' | '.join(f'{x:.1%}' for x in vals)+' |')
    lines += ['', 'Each target arm uses four target support roots and the same target update budget. Source-pretrained arms use eight source roots and additional source updates; the source-sham arm matches that extra training budget. These are few-shot, selection-exposed development comparisons, not zero-shot transfer.']
else:lines.append('The registered transfer comparison has not completed.')
lines += ['', '## Validation and limits', '',
          f"- The exact Boolean interpreter and AGN-02 oracle audited {reg['roots']} roots and {reg['prompts']} prompts; the Boolean audit found {canon['shared_classes']} shared train/development library classes under the declared symmetries. Earlier exposed AGN state pairs were excluded.",
          '- The CPU-native reader passed exact repeatability on a preregistered prompt. Native full-vocabulary head parity passed on three training-site states; the post-hoc selected-token baseline also matched those native logits. A separate synthetic integration fixture checked all eight readout arms, option-order accounting and both transfer directions. Result reconciliation verified splits, labels, sham balance, checkpoint hashes and Q4 residual bounds.',
          '- Only four development roots per family are available. Their shared templates and overlapping training context limit generalization; there is no causal or BF16-transfer claim. The previous EvalMath preflight returned pilot-only, with no calibrated sham tail or confirmatory power.',
          '- The failed CPU straight-through head-gradient gate remains in force. Direct classifier gradients do not pass through the Q4 model or head.',
          '', 'Cases, native captures, checkpoints, detailed score rows and supervisor receipts are stored in `D:\\Codex\\q4-balanced-boolean-agn02-20261208`. [Frozen plan](PLAN.md) · [Prior-data preflight](prior-preflight-result.json)']
(out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('report written')
