# BPD research summary

## LVMI-02: cross-visit causal transport

**Status: proposed extension.** This note records the evidence motivating its controls. No LVMI-02 training, three-visit Lean certificate, or fresh-root result is being claimed here.

**Design input: independently fitting the wrong-clock control recovered 92.9% of the apparent aligned-clock closure advantage in SUB-06.** The remaining advantage was +0.0017506 hidden-state RMS, below the registered +0.010 floor. Both figures come from [SUB-06's frozen report](https://github.com/MoralityLabAI/BPD/blob/2a8e0f59d96a3455617b9cc58ef1411248b4b205/mechinterp/bpd/experiments/sub06/RESULTS_20261118.md), not LVMI-02. The original SUB-06 contrast used independent wrong-clock fits with the same discovery data, architecture and optimization budget. A post-fit time shuffle is too weak as the sole control. See [the archived SUB-06 source and receipts](research/causal-quotients/PR%23119/).

**Existing LVMI evidence:** [LVMI-01](https://github.com/MoralityLabAI/BPD/tree/dcda7afed8d96ee41977178cf5db4872e42cbd27/research/lean_mechinterp/lvmi01) reports that all 30 tied/untied models passed the eight clean cases while 18 controls had certified intervention failures. The theorem covers the exported integer model, exposed Boolean cases and **two** visits, not arbitrary recurrence or fresh-root transfer.

**Next test:** Add a third visit. On independent development roots compare raw shifts, train-fit transported shifts, and a minimal upstream-bundle swap. Use both a shuffled-map sham and an independently fitted wrong-clock control under the same fit budget and realized physical dose. Exclude answers from donor state, include matched suffixes and reset/corruption accounting, and score the complete predicted continuation signature. Report Lean's exact finite scope separately from fresh-root generalization. A failed raw shift does not distinguish a change of coordinates from missing upstream state.

See also: [BPD research utility map](research/UTILITY_MAP.md) and [the source archive](research/PR_ARCHIVE.md).

[LVMI-01 source-only snapshot](research/causal-quotients/PR%23340/) includes the two-visit factory, checker and tests; use the pinned original for its generated proof artifacts. [Remaining BPD PR dispositions](BPD_PR_CLOSEOUT.md) separates the unfinished work from CI-only blockers.
