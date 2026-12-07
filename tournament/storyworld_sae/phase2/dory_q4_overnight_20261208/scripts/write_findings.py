"""Produce a concise evidence-linked note from completed overnight receipts."""
import json
from pathlib import Path

out = Path(__file__).resolve().parent.parent / 'outputs'
def read(name):
    return json.loads((out/name).read_text())

cross = read('q4-more-gym-crossfit-cpu/CONDITIONAL.json')['equal_root_accuracy']
major = read('q4-more-gym-crossfit-cpu/MAJORITY_BASELINE.json')['equal_root_accuracy']
extra = read('q4-extra-derivative-replication/SUMMARY.json')['mean_equal_root_accuracy']
overlap = read('q4-boolean-exploratory-readout/UNORDERED_LIBRARY_AUDIT.json')
boolean = read('q4-long-boolean-cpu/result.json')
lines = ['# Dory Q4 overnight findings', '',
         'These are adaptive engineering results on the local Q4_K_M checkpoint, not a sealed evaluation or a BF16 transfer test. Lens scores are readouts of captured activations; they are not model updates, free-generation accuracy, or causal evidence.', '',
         '## Lens experiments', '',
         f"- **45-root, nine-family cross-fit:** fixed global 18-token roster, equal-root accuracy: training-family majority {major:.1%}, raw head {cross['raw']:.1%}, forward lens {cross['forward']:.1%}, paired-consistency lens {cross['swap_consistency']:.1%}. Results vary by family. BSAR-05 is 100% for the majority baseline as well as the lenses. Five folds are root-disjoint, but were designed after earlier exposure; folds 0–2 used CUDA and 3–4 CPU, confounding fold and backend. Some valid actions can tie. [Family comparison](q4-more-gym-crossfit-cpu/COMPARISON.md)",
         f"- **15-root CPU-native derivative-free pilot:** four optimizer seeds on the same roots average {extra['forward']:.1%} for the true-label lens and {extra['sham']:.1%} for a label-rotation sham; the training-majority baseline is 60.0%. The lens did not beat these controls. Seeds reuse roots, and the sham is degenerate in some families. [Seed report](q4-extra-derivative-replication/SUMMARY.md)",
         '- The CPU-native Q8_K output head passed forward reconstruction checks, but the predeclared straight-through finite-direction check passed at only one of three actual gym-site states. The planned gradient-based extra-gym cross-fit was held; the derivative-free experiment is a separate adaptive method. [Site check](q4-extra-site-gradient/result.json)',
         f"- **Boolean exploratory panel:** {overlap['exploratory_roots_in_training_class']}/{overlap['exploratory_roots']} libraries overlap training under operation reordering and bit relabeling; including the ordered program word yields {overlap['program_word_audit']['shared_classes']} shared structural program classes. Thus the panel contains new program sequences, but does not test wholly new unordered operation libraries. [Audit](q4-boolean-exploratory-readout/UNORDERED_LIBRARY_AUDIT.json)", '',
         '## Longer engineering traces', '',
         f"- The CPU-native Boolean inverse retry reached {boolean['tokens']} tokens and stopped at its cap; its oracle outcome is unresolved. Its token journal and result hash were verified. The earlier CUDA continuation shared its first {boolean['source_cuda_common_prefix_tokens']} token IDs, but backend and context differ. [Trace](q4-long-boolean-cpu/result.json)"]
relay_path = out/'q4-long-relay-cpu/result.json'
if relay_path.exists():
    relay = read('q4-long-relay-cpu/result.json')
    verdict = 'unresolved' if relay['oracle_pass'] is None else ('pass' if relay['oracle_pass'] else 'fail')
    lines.append(f"- The CPU-native Relay Audit retry stopped at {relay['tokens']} tokens ({relay['stop']}); oracle verdict: {verdict}. It resumed from a verified 636-token journal after a monitor error, and its final journal was verified. [Trace](q4-long-relay-cpu/result.json)")
else:
    lines.append('- The CPU-native Relay Audit retry is not yet represented by a completed result receipt. Its journal and supervisor logs are retained in the Relay output directory.')
lines += ['', '## What this does and does not establish', '',
          'The Q4 checkpoint can support small activation-only lens experiments on this hardware, and some exploratory readouts exceed simple baselines. The negative controls, label coverage, family imbalance, backend changes and failed finite-direction check prevent a broader claim of reliable lens guidance. The unavailable BF16 checkpoint and matched activations were not tested for transfer.', '',
          'The CPU jobs used an 8 GiB cgroup and a 1.5 GiB disk reserve. GPU jobs used a separate 2 GiB disk reserve; free disk remained below that threshold during the later work. [Next-study design](NEXT_LENS_STUDY.md) · [Detailed status](OVERNIGHT_STATUS.md)']
(out/'OVERNIGHT_FINDINGS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
print('findings written')
