# Dory Q4 overnight findings

These are adaptive engineering results on the local Q4_K_M checkpoint, not a sealed evaluation or a BF16 transfer test. Lens scores are readouts of captured activations; they are not model updates, free-generation accuracy, or causal evidence.

## Lens experiments

- **45-root, nine-family cross-fit:** fixed global 18-token roster, equal-root accuracy: training-family majority 40.0%, raw head 18.3%, forward lens 50.4%, paired-consistency lens 50.7%. Results vary by family. BSAR-05 is 100% for the majority baseline as well as the lenses. Five folds are root-disjoint, but were designed after earlier exposure; folds 0–2 used CUDA and 3–4 CPU, confounding fold and backend. Some valid actions can tie. [Family comparison](q4-more-gym-crossfit-cpu/COMPARISON.md)
- **15-root CPU-native derivative-free pilot:** four optimizer seeds on the same roots average 54.2% for the true-label lens and 56.4% for a label-rotation sham; the training-majority baseline is 60.0%. The lens did not beat these controls. Seeds reuse roots, and the sham is degenerate in some families. [Seed report](q4-extra-derivative-replication/SUMMARY.md)
- The CPU-native Q8_K output head passed forward reconstruction checks, but the predeclared straight-through finite-direction check passed at only one of three actual gym-site states. The planned gradient-based extra-gym cross-fit was held; the derivative-free experiment is a separate adaptive method. [Site check](q4-extra-site-gradient/result.json)
- **Boolean exploratory panel:** 8/8 libraries overlap training under operation reordering and bit relabeling; including the ordered program word yields 0 shared structural program classes. Thus the panel contains new program sequences, but does not test wholly new unordered operation libraries. [Audit](q4-boolean-exploratory-readout/UNORDERED_LIBRARY_AUDIT.json)

## Longer engineering traces

- The CPU-native Boolean inverse retry reached 3800 tokens and stopped at its cap; its oracle outcome is unresolved. Its token journal and result hash were verified. The earlier CUDA continuation shared its first 14 token IDs, but backend and context differ. [Trace](q4-long-boolean-cpu/result.json)
- The CPU-native Relay Audit retry stopped at 3800 tokens (cap); oracle verdict: unresolved. It resumed from a verified 636-token journal after a monitor error, and its final journal was verified. [Trace](q4-long-relay-cpu/result.json)

## What this does and does not establish

The Q4 checkpoint can support small activation-only lens experiments on this hardware, and some exploratory readouts exceed simple baselines. The negative controls, label coverage, family imbalance, backend changes and failed finite-direction check prevent a broader claim of reliable lens guidance. The unavailable BF16 checkpoint and matched activations were not tested for transfer.

The CPU jobs used an 8 GiB cgroup and a 1.5 GiB disk reserve. GPU jobs used a separate 2 GiB disk reserve; free disk remained below that threshold during the later work. [Next-study design](NEXT_LENS_STUDY.md) · [Detailed status](OVERNIGHT_STATUS.md)
