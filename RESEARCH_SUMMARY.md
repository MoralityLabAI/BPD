# BPD research summary

## LVMI-02: cross-visit causal transport

**Status: completed CPU development pilot; confirmation blocked.** See the [pinned LVMI-02 results](https://github.com/MoralityLabAI/BPD/blob/2aeb7e100130a404a17641c2dfd9247430383314/research/lean_mechinterp/lvmi02/RESULTS.md). On 12 independent three-visit tied model roots, a frozen integer transport scored 58.68% versus 60.42% for the raw cross-visit shift on joint reversible correctness (−1.74 percentage points; 95% root-bootstrap interval [−30.90, +31.60]). It substantially recovered three roots and hurt nine. The broader same-visit donor bundle reached 100% with zero same-state corruption, at nearly twice the mean displacement of the transported shift. That diagnostic is not dose-matched and does not establish cross-visit transfer. The untied comparator improved from 8.68% to 24.83% but missed registered gates, including sham separation and reset preservation.

**Evidence boundary:** Lean kernel-checked 34 exported integer models on the finite four-state fixture. This verifies exact replay, not generalization. The pilot reported shuffled-map and matched random-write controls; it did not document a separately fitted wrong-clock control. No confirmation data were used.

**Design input: independently fitting the wrong-clock control recovered 92.9% of the apparent aligned-clock closure advantage in SUB-06.** The remaining advantage was +0.0017506 hidden-state RMS, below the registered +0.010 floor. Both figures come from [SUB-06's frozen report](https://github.com/MoralityLabAI/BPD/blob/2a8e0f59d96a3455617b9cc58ef1411248b4b205/mechinterp/bpd/experiments/sub06/RESULTS_20261118.md), not LVMI-02. The original SUB-06 contrast used independent wrong-clock fits with the same discovery data, architecture and optimization budget. A post-fit time shuffle is too weak as the sole control. See [the archived SUB-06 source and receipts](research/causal-quotients/PR%23119/).

**Existing LVMI evidence:** [LVMI-01](https://github.com/MoralityLabAI/BPD/tree/dcda7afed8d96ee41977178cf5db4872e42cbd27/research/lean_mechinterp/lvmi01) reports that all 30 tied/untied models passed the eight clean cases while 18 controls had certified intervention failures. The theorem covers the exported integer model, exposed Boolean cases and **two** visits, not arbitrary recurrence or fresh-root transfer.

**Next test:** On frozen independent roots, compare a minimal upstream-bundle edit and a narrow edit at matched realized displacement before training another predictor. Keep the full upstream swap as a separate positive diagnostic. Add an independently fitted wrong-clock control alongside the shuffled-map and random-write shams. Score joint continuation correctness and reset/same-state corruption. Do not treat this pilot as validation of a particular H/L edit or of a reusable transport map.

See also: [BPD research utility map](research/UTILITY_MAP.md) and [the source archive](research/PR_ARCHIVE.md).

[LVMI-01 source-only snapshot](research/causal-quotients/PR%23340/) includes the two-visit factory, checker and tests; use the pinned original for its generated proof artifacts. [Remaining BPD PR dispositions](BPD_PR_CLOSEOUT.md) separates the unfinished work from CI-only blockers.
