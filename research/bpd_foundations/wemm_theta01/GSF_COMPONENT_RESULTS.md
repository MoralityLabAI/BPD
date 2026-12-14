# Shared BPD components in GSF-10 Theta feedback

**Pass-selected BPD components did not add recoveries.** At visit 3, WeMM-conditioned Theta and the direct task gradient in the same eight components both finished at 33/72 correct, with zero recoveries and zero corruptions relative to the frozen transformer. WeMM's mean correct-token probability gain over direct feedback was **+0.000049**, against a registered **+0.02** meaningful minimum and a **0.005266** matched-sham bound. [Protocol](GSF_COMPONENT_PROTOCOL.md) · [Metrics and roster](gsf_component_metrics.json) · [Strict EvalMath](gsf_component_preflight.json)

| Feedback arm | Final correct after visit-1 write | Final correct after visit-3 write | Visit-3 final mean correct-token probability | Visit-3 recoveries / corruptions |
|---|---:|---:|---:|---:|
| Frozen | 33/72 | 33/72 | 0.428921 | 0 / 0 |
| Shared initial proposal | 34/72 | 34/72 | 0.428821 | 1 / 0 |
| Late BPD mask, direct gradient | 32/72 | 33/72 | 0.428539 | 0 / 0 |
| Late BPD mask, WeMM/Theta | 32/72 | 33/72 | 0.428588 | 0 / 0 |
| Late BPD mask, native Qwen/Theta | 32/72 | 33/72 | 0.428219 | 0 / 0 |
| Late BPD mask, wrong-key WeMM/Theta | 32/72 | 33/72 | 0.428466 | 0 / 0 |
| Early BPD mask, WeMM/Theta | 31/72 | 32/72 | 0.428617 | 0 / 1 |
| Random mask A, WeMM/Theta | 33/72 | 34/72 | 0.429916 | 1 / 0 |
| Random mask B, WeMM/Theta | 33/72 | 34/72 | 0.429693 | 1 / 0 |
| Unrestricted WeMM/Theta | 32/72 | 33/72 | 0.430459 | 0 / 0 |

The early and late masks shared **four of eight** components. Within the late mask, the three WeMM steps had cosines **0.651, 0.392, and 0.640** to the corresponding unpreconditioned gradient at the same point in the trajectory. Theta therefore altered the direction of the applied component update while keeping the component span fixed. Neither selected mask exceeded the frozen final accuracy at either visit. The early mask corrupted one final prediction even when delivered at visit 3. At that visit, both random masks recovered the same fresh prefix, case 1. The shared initial proposal recovered case 40 there and recovered case 1 with a visit-1 write. The random-mask recovery was available from the starting proposal under a different delivery time. [Per-case correction audit](gsf_component_audit.json)

The comparison uses four causal visits of one trained model, 48 fit-only prefixes and 72 fresh development prefixes. The 6,264 excluded prefixes include both earlier GSF feedback rosters. The decomposition uses one shared analytical read/write pair for the native output matrix. The mask ranking uses fit-only final-loss derivatives. All component paths apply the pinned BPD `add_alpha` intervention before the same spherical state write. This measures the selected component span and feedback rule for this checkpoint. The strict planner returned `PILOT_EFFECT_BELOW_FLOOR` and exit 2. The experiment designates no confirmation cohort.

## Verification and resource use

- The independent audit checked **24** proposal weight updates, **1,296** matched state writes, and **14** native BPD versus dense-equivalent intervention paths. The largest full-head difference between those paths was **1.07 × 10⁻⁵** with identical decisions. Earlier visits and untouched positions were bitwise equal to the native trace. Maximum relative weight-dose error was **2.84 × 10⁻⁷**, maximum relative state-chord error was **7.84 × 10⁻⁷**, and maximum update residue outside the selected component span was **2.57 × 10⁻⁶**.
- The initial launch stopped at the inherited host-memory check before loading models. The CPU retry completed in **48.28 s**, with **1.26 GiB** peak sampled RSS and **3.58 GiB** minimum sampled available RAM. It reused the verified WeMM and Qwen vectors and ran without model downloads or GPU allocation. All 14 family tests passed. [Replay commands](GSF_COMPONENT_REPLAY.md)

Across the recurrent revision GRUs and both GSF-10 pilots, the best-supported leverage was the task feedback and where the intervention entered the recurrence. Aligned WeMM conditioning has yet to separate from matched controls at the registered practical floors. A stronger BPD test would give a known intermediate write a controlled, reversible lesion and ask whether a fit-selected component restores the specific error at matched dose on another trained checkpoint.
