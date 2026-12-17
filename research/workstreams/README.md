# BPD research workstreams

Inventory of the 90 open PRs at the start of the 2026-12-07 triage, with the merges completed during that pass. Branch heads are pinned as observed. A draft/open label describes GitHub state at the snapshot, not scientific readiness. This index does not certify the unreviewed PRs.

- [Method versions and historical experiment index](../../VERSION_INDEX.md)
- [Repository handoff and evidence rules](../../AGENTS.md)
- [LVMI01: Lean-checked mechanistic training factory](../lean_mechinterp/lvmi01/README.md): exact finite integer transformers, paired tied/untied training, complete intervention certificates and checked counterexample feedback.
- [LVMI02: Cross-visit causal state transport](../lean_mechinterp/lvmi02/README.md): three-visit CPU-only causal transfer test (`raw` vs rank-limited `transported` vs minimal `upstream bundle`), disjoint continuation & root splits, separate 2-visit extrapolation diagnostic, EvalMath `--report --strict` audit, and Lean 4.19.0 exact finite replay certificates.

Each workstream has its own directory below. Source and artifact paths are left intact to preserve receipt hashes, tests, and stacked ancestry. Keep subsequent receipts next to their source; link them here instead of copying or moving locked bundles. For scored experiments track the exact head and merged SHA, evidence tier, independent roots, matched controls, replay path, and admission/next action. Registered or synthetic evidence, native developmental evidence, and separately authorized confirmation are distinct.

| Workstream | PRs in snapshot | Merged in this pass |
|---|---:|---:|
| [methods and tournament](methods-and-tournament/README.md) | 3 | 2 |
| [looptrace and native lenses](looptrace-and-native-lenses/README.md) | 14 | 0 |
| [geometry and observability](geometry-and-observability/README.md) | 27 | 1 |
| [allocation and optimization](allocation-and-optimization/README.md) | 9 | 0 |
| [behavioral gyms and credit](behavioral-gyms-and-credit/README.md) | 7 | 2 |
| [ldt and sparse routing](ldt-and-sparse-routing/README.md) | 19 | 0 |
| [fusion and runtime](fusion-and-runtime/README.md) | 8 | 0 |
| [archived pilots and tooling](archived-pilots-and-tooling/README.md) | 3 | 0 |
