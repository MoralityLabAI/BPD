"""Write a compact, evidence-linked progress note from completed local artifacts."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parent.parent/'outputs'
now=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S Taipei')
lines=['# Dory Q4 lens work',f'Updated: {now}.','',
       'Model: Dory1.0-4B Q4_K_M, SHA-256 `7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab`, two-loop CUDA unless a run says otherwise.',
       'All current lens scores use training or previously exposed engineering roots. They do not establish held-out generalization, native end-to-end gradients, BF16 transfer, or causal effects.','']
def load(path): return json.loads((root/path).read_text())
if (root/'q4-head-gradient/result.json').exists():
    d=load('q4-head-gradient/result.json')
    lines += ['- Head instrument: independent Q8-matched full-head replay '+d['forward_gate']+f" (max absolute error {d['max_absolute_error']:.8f}); surrogate finite-direction test "+d['surrogate_finite_gate']+f" ({d['directions_with_resolved_match']}/3 directions). [Receipt](q4-head-gradient/result.json)"]
if (root/'q4-lens-engineering/summary.json').exists():
    d=load('q4-lens-engineering/summary.json')
    lines += [f"- Original six-case Q4 engineering gate: {d['verdicts']}; null denotes a 2,048-token cap. The first false is a correct state with extra text after the required final answer line. [Receipt](q4-lens-engineering/summary.json)"]
for name in ('q4-reduced-engineering','q4-reasoning-engineering','q4-four-loop-engineering'):
    if (root/name/'summary.json').exists():
        d=load(name+'/summary.json'); lines += [f"- {name}: {d['verdicts']}; null denotes a capped response. [Receipt]({name}/summary.json)"]
if (root/'q4-expanded-lens-pilot/summary.json').exists():
    a=load('q4-expanded-lens-pilot/forward-final.json')['by_family']; b=load('q4-expanded-lens-pilot/swap_consistency-final.json')['by_family']
    lines += ['', '## Multi-gym engineering fit','', '| Family | Roots | Forward top-1 | Swap arm top-1 |','| --- | ---: | ---: | ---: |']
    counts=load('q4-expanded-lens-pilot/summary.json')['families']
    for family in sorted(a):
        lines.append(f"| {family} | {counts[family]} | {a[family]['top1']}/{a[family]['n']} | {b[family]['top1']}/{b[family]['n']} |")
    lines += ['', 'Each root is repeated across six layer sites; these are in-sample state readouts. Swap consistency is an action/presentation engineering control, not a qualified reversible semantic lens. [Forward](q4-expanded-lens-pilot/forward-final.json) · [Swap](q4-expanded-lens-pilot/swap_consistency-final.json)','']
for folder,label in (('q4-boolean-lens-pilot','Boolean lenses'),('q4-boolean-normalized-lens-pilot','Normalized Boolean lenses')):
    if (root/folder/'summary.json').exists():
        lines += [f'## {label}','','| Arm | Full-vocabulary top-1 | Conditional eight-state top-1 | Mean target mass | Mean transport KL |','| --- | ---: | ---: | ---: | ---: |']
        for arm in ('forward','reversible'):
            d=next(iter(load(folder+'/'+arm+'-final.json')['metrics']['by_family'].values()))
            lines.append(f"| {arm} | {d['top1']}/{d['n']} | {d['semantic_top1']}/{d['n']} | {d['mean_target_mass']:.4f} | {d['mean_consistency_kl']:.4f} |")
        lines += ['',f"These are 16 simplified Boolean training roots, eight starts and six sites, with two exact verifier-related ticks. The conditional chance level is 12.5%. [Forward]({folder}/forward-final.json) · [Reversible]({folder}/reversible-final.json)",'']
for folder,label in (('q4-boolean-unspoken-readout','Unspoken-state readout'),('q4-boolean-normalized-unspoken-readout','Normalized unspoken-state readout')):
    if (root/folder/'summary.json').exists():
        d=load(folder+'/summary.json'); groups=d['groups']; sites=load(folder+'/registration.json')['sites']
        lines += [f'## {label}','','| Arm | Tick 1 conditional | Tick 2 conditional | Final state conditional |','| --- | ---: | ---: | ---: |']
        for arm in ('raw','forward','reversible'):
            cols=[]
            for tick in (1,2,3):
                subset=[groups[f'{arm}|site|{site}|tick{tick}'] for site in sites]
                cols.append(f"{sum(x['conditional_top1'] for x in subset)}/{sum(x['n'] for x in subset)}")
            lines.append('| '+arm+' | '+' | '.join(cols)+' |')
        lines += ['',f"Final-answer prompts use the same 16 training roots. The first two states are unspoken; all six sites are reported without selecting one. These are not free-generation scores. [Full readout]({folder}/summary.json)",'']
if (root/'q4-radius-lens-pilot/summary.json').exists():
    lines += ['- The selection-exposed 0.4-radius comparison completed on the same expanded fit roots. [Forward](q4-radius-lens-pilot/forward-final.json) · [Swap](q4-radius-lens-pilot/swap_consistency-final.json)','']
if (root/'q4-more-lens-pilot/summary.json').exists():
    d=load('q4-more-lens-pilot/summary.json'); lines += [f"- The further multi-gym fit completed on {d['roots']} training roots. Tinker and Hypergame labels are verified selected actions and can have ties. [Summary](q4-more-lens-pilot/summary.json)",'']
if (root/'q4-more-normalized-lens-pilot/summary.json').exists():
    forward=load('q4-more-normalized-lens-pilot/forward-final.json')['by_family']
    paired=load('q4-more-normalized-lens-pilot/swap_consistency-final.json')['by_family']
    lines += ['## Normalized multi-gym training fit','','| Family | Forward | Paired consistency |','| --- | ---: | ---: |']
    for family,v in sorted(forward.items()):
        lines.append(f"| {family} | {v['top1']}/{v['n']} | {paired[family]['top1']}/{v['n']} |")
    lines += ['', 'These are training rows across repeated sites, from 45 roots. Tinker and Hypergame labels are verified selected actions and can have ties. This selection-exposed fit does not establish generalization. [Forward](q4-more-normalized-lens-pilot/forward-final.json) · [Paired consistency](q4-more-normalized-lens-pilot/swap_consistency-final.json)','']
if (root/'q4-more-gym-crossfit/PARTIAL_CONDITIONAL.json').exists() and not (root/'q4-more-gym-crossfit-cpu/CONDITIONAL.json').exists() and not (root/'q4-more-gym-crossfit/summary.json').exists():
    d=load('q4-more-gym-crossfit/PARTIAL_CONDITIONAL.json'); a=d['equal_root_accuracy']
    lines += ['## Partial root-disjoint fixed-roster readout','',
      f"Three of five folds are complete ({d['completed_roots']} of {d['total_roots']} roots). Equal-root conditional accuracy over the fixed global 18-token roster: raw {a['raw']:.1%}, forward {a['forward']:.1%}, paired consistency {a['swap_consistency']:.1%}.",
      '', 'This is post-hoc exploratory development on previously exposed roots. The global roster includes irrelevant options for some families; family counts are small and some selected actions have ties. It is not a sealed final test or a free-generation score. [Partial readout](q4-more-gym-crossfit/PARTIAL_CONDITIONAL.md)','']
if (root/'q4-more-gym-crossfit-cpu/custody-audit.json').exists():
    d=load('q4-more-gym-crossfit-cpu/custody-audit.json')
    lines += [f"The mixed-backend continuation has verified {len(d['verified_folds'])} of five folds and {d['verified_roots']} of {d['total_roots']} test roots. Folds 0–2 used GPU and folds 3–4 use CPU, so backend and fold are confounded. [Custody audit](q4-more-gym-crossfit-cpu/custody-audit.json)",'']
if (root/'q4-more-gym-crossfit-cpu/MAJORITY_BASELINE.json').exists():
    d=load('q4-more-gym-crossfit-cpu/MAJORITY_BASELINE.json'); c=load('q4-more-gym-crossfit-cpu/CONDITIONAL.json')['equal_root_accuracy']
    lines += ['## Exploratory root-disjoint multi-gym comparison','',
       f"Across 45 roots and all five folds, equal-root fixed-global-roster accuracy is {d['equal_root_accuracy']:.1%} for a per-family majority baseline fitted on training roots, {c['raw']:.1%} for the raw head, {c['forward']:.1%} for the forward lens and {c['swap_consistency']:.1%} for paired consistency.",
       '', 'The baseline also gets every BSAR-05 example in this panel, so its perfect lens score does not by itself distinguish learning from label imbalance. The folds were designed after earlier exposed results, backend varies by fold, the global roster can include irrelevant options, family counts are small, and some actions have ties. [Per-family comparison](q4-more-gym-crossfit-cpu/COMPARISON.md) · [Q4 CPU parity](q4-cpu-head-preflight/result.json)','']
if (root/'q4-more-gym-crossfit-cpu/LABEL_COVERAGE.json').exists():
    d=load('q4-more-gym-crossfit-cpu/LABEL_COVERAGE.json')
    lines += [f"A post-hoc audit found {d['same_family_unseen_units']} of {d['target_units']} held-out root/target units absent from their family’s training labels, including {d['globally_unseen_units']} absent from all training families. Token identity does not establish semantic equivalence across families. [Label coverage](q4-more-gym-crossfit-cpu/LABEL_COVERAGE.md)",'']
if (root/'q4-four-loop-cpu-engineering/summary.json').exists():
    d=load('q4-four-loop-cpu-engineering/summary.json')
    lines += [f"The four-loop CPU-native retry completed with verdicts {d['verdicts']}; the exact six-case competence gate remains unqualified. It reused the exposed engineering cases and differs in backend from the earlier CUDA retry. [Summary](q4-four-loop-cpu-engineering/summary.json)",'']
if (root/'q4-cpu-native-head/q8k-result.json').exists():
    d=load('q4-cpu-native-head/q8k-result.json')
    lines += [f"The CPU-native Q8_K head replay {d['status']} on one matched prompt, with maximum full-vocabulary error {d['max_abs']:.3g}; it differs from the CUDA Q8_1 activation quantizer. [CPU native head](q4-cpu-native-head/q8k-result.json)",'']
if (root/'q4-cpu-q8k-gradient/torch-full-head-parity.json').exists():
    d=load('q4-cpu-q8k-gradient/torch-full-head-parity.json'); bit=load('q4-cpu-q8k-gradient/torch-rounding-audit.json')
    lines += [f"CPU Q8_K finite checks passed the direction gate on three directions. The integer quantization codes matched across {bit['states']} states, while a strict bitwise scale check failed at {bit['max_dequantized_abs_error']:.3g}; full-vocabulary torch replay nevertheless {d['status']} the original tolerance on {d['states']} states, max error {d['max_abs']:.3g}. [Finite checks](q4-cpu-q8k-gradient/result.json) · [Bitwise audit](q4-cpu-q8k-gradient/torch-rounding-audit.json) · [Full replay](q4-cpu-q8k-gradient/torch-full-head-parity.json)",'']
if (root/'q4-datagoblin-extra/capture-result.json').exists():
    d=load('q4-datagoblin-extra/capture-result.json')
    lines += [f"The additional CPU-native panel captured {d['roots']} source-train roots at six sites: BPD COG-04, BSAR-09, and MOLT-GOBLIN-01. COG useful rules may tie and BSAR labels are imbalanced. [Capture](q4-datagoblin-extra/capture-result.json) · [Fold plan](q4-extra-gym-crossfit/PLAN.md)",'']
if (root/'q4-extra-site-gradient/result.json').exists():
    d=load('q4-extra-site-gradient/result.json')
    lines += [f"The predeclared extra-gym site check reports head replay {d['forward_gate']} and finite-direction gate {d['surrogate_finite_gate']} ({d['resolved_sites']} of three sites). This is a small surrogate check, not a causal or BF16 result. [Site check](q4-extra-site-gradient/result.json)",'']
if (root/'q4-extra-derivative-free/feasibility.json').exists():
    d=load('q4-extra-derivative-free/feasibility.json')
    lines += [f"After the STE site gate failed, a separate adaptive derivative-free exact-forward pilot had feasibility {d['status']} on three previously exposed states. This only establishes local loss reductions, not generalization. [Feasibility](q4-extra-derivative-free/feasibility.json)",'']
if (root/'q4-extra-derivative-free/ROOT_SUMMARY.json').exists():
    d=load('q4-extra-derivative-free/ROOT_SUMMARY.json'); a=d['equal_root_accuracy']
    lines += [f"The 15-root derivative-free pilot produced equal-root fixed-roster accuracy of {a['forward']:.1%} for the true-label lens, {a['sham']:.1%} for the label-rotation sham, and {a['majority']:.1%} for the training-majority baseline. It did not beat either control. [Comparison](q4-extra-derivative-free/COMPARISON.md)",'']
if (root/'q4-extra-derivative-free/displacement-audit.json').exists():
    d=load('q4-extra-derivative-free/displacement-audit.json')
    lines += [f"The derivative-free residual bound audit {d['status']} on the captured panel. [Displacement audit](q4-extra-derivative-free/displacement-audit.json)",'']
if (root/'q4-extra-derivative-replication/SUMMARY.json').exists():
    d=load('q4-extra-derivative-replication/SUMMARY.json'); a=d['mean_equal_root_accuracy']
    lines += [f"Across four optimizer seeds on the same 15 roots, equal-root fixed-roster accuracy averaged {a['forward']:.1%} for the true-label lens and {a['sham']:.1%} for the sham; the seeds are not independent roots. [Seed report](q4-extra-derivative-replication/SUMMARY.md)",'']
if (root/'q4-extra-derivative-replication/displacement-audit.json').exists():
    d=load('q4-extra-derivative-replication/displacement-audit.json')
    lines += [f"The residual-bound audit {d['status']} for {len(d['audits'])} additional-seed checkpoints on the captured panel. [Audit](q4-extra-derivative-replication/displacement-audit.json)",'']
if (root/'q4-long-boolean-cpu-preflight-v2/result.json').exists():
    d=load('q4-long-boolean-cpu-preflight-v2/result.json')
    lines += [f"The journalled CPU Boolean runtime preflight {d['status']} on a 20-token comparison, prefix replay, and replay-only check. This does not establish long-context or CUDA parity. [Preflight](q4-long-boolean-cpu-preflight-v2/result.json)",'']
if (root/'q4-long-boolean-cpu/result.json').exists():
    d=load('q4-long-boolean-cpu/result.json')
    lines += [f"The adaptive CPU-native Boolean inverse retry ended at {d['tokens']} tokens with stop {d['stop']} and oracle verdict {d['oracle_pass']}. Its common token prefix with the earlier capped CUDA retry was {d['source_cuda_common_prefix_tokens']} tokens. The CPU backend and context differ; this is not BF16 transfer. [Trace result](q4-long-boolean-cpu/result.json)",'']
if (root/'q4-long-relay-cpu/result.json').exists():
    d=load('q4-long-relay-cpu/result.json')
    lines += [f"The adaptive CPU-native Relay retry ended at {d['tokens']} tokens with stop {d['stop']} and oracle verdict {d['oracle_pass']}; its common prefix with the earlier capped CUDA retry was {d['source_cuda_common_prefix_tokens']} tokens. It resumed after a monitor error by replaying and verifying its 636-token journal. [Trace result](q4-long-relay-cpu/result.json)",'']
if (root/'q4-boolean-exploratory-readout/summary.json').exists():
    folder='q4-boolean-exploratory-readout'; d=load(folder+'/summary.json'); groups=d['groups']; sites=load(folder+'/registration.json')['sites']
    lines += ['## Exploratory new-library readout','','| Arm | Tick 1 conditional | Tick 2 conditional | Final state conditional |','| --- | ---: | ---: | ---: |']
    for arm in ('raw','forward','reversible'):
        cols=[]
        for tick in (1,2,3):
            subset=[groups[f'{arm}|site|{site}|tick{tick}'] for site in sites]
            cols.append(f"{sum(x['conditional_top1'] for x in subset)}/{sum(x['n'] for x in subset)}")
        lines.append('| '+arm+' | '+' | '.join(cols)+' |')
    lines += ['',f"Eight canonical Boolean library identities are distinct from the fitting roots, but the panel was designed after the initial results and uses the same simplified grammar. It is exploratory development, not a sealed final evaluation. Each prompt is repeated at six sites, so rows are not independent. [Full readout]({folder}/summary.json) · [Root-level descriptives]({folder}/root-descriptives.json)",'']
    if (root/folder/'UNORDERED_LIBRARY_AUDIT.json').exists():
        u=load(folder+'/UNORDERED_LIBRARY_AUDIT.json')
        lines += [f"A later audit allowing operation reordering and bit relabeling finds that {u['exploratory_roots_in_training_class']} of {u['exploratory_roots']} exploratory libraries share a class with training libraries. Including the program word yields {u['program_word_audit']['shared_classes']} shared structural program classes under those relabelings. This limits new-library claims, while distinguishing the new program sequences. [Library and program audit]({folder}/UNORDERED_LIBRARY_AUDIT.json)",'']
if len(sys.argv)>1:
    lines += ['## Currently observed work','',sys.argv[1],'']
lines += ['## Resource and custody notes','',
          'GPU work uses a VRAMorama lease, an 8 GiB WSL memory cgroup, a temperature guard, checkpoint or receipt journaling, and a 2 GiB output-drive free-space stop. The Q4 head uses a straight-through surrogate whose finite changes were checked locally; it is not native end-to-end differentiation.',
          'The earlier BF16 checkpoint and its captures are not present in this environment, so Q4-to-BF16 activation, gradient and perturbation transfer has not been tested.',
          '', '[Proposed next study](NEXT_LENS_STUDY.md)']
(root/'OVERNIGHT_STATUS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('status written')
