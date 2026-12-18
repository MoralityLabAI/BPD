# Luis M. Montoya (2026) — BPD Triage

> **Scope note:** Montoya does **not** work on looped transformers or recursive layer architectures. His only test-time-update project (`Warm-starting-TTT-E2E`) has **withdrawn results** and is excluded. The two entries below are included strictly under `BPD`'s **Behavior Tracing** and **Eval Math / Baseline Discipline** subsections—not under Looped Architecture Theory.

---

## 1. Included Entries

### Entry 1 — Behavior Tracing & Parameter-to-Behavior Coupling

- **Montoya, L. M., Haskins, R., & Adams, B. (2026).** *Towards Measuring and Detecting Unverbalized Evaluation Awareness.* ICML 2026 Workshop on Mechanistic Interpretability (Poster). [OpenReview](https://openreview.net/forum?id=zGmgeR0f4D) · [Code (`Non-verbal-Eval-Awareness`)](https://github.com/lmmontoya-ai/Non-verbal-Eval-Awareness)
- **Relevance to `BPD`:**
  - **Why Behavior Tracing > Transcript Auditing:** Empirically separates three layers—explicit verbalization, internal activation state, and realized behavioral policy—showing that behavior remains coupled to internal context even when surface reasoning is scrubbed (`0%` audited verbalization, `+7.0pp` / `+65.3pp` residual policy gap).
  - **Adapter / Parameter Coupling Anchor:** The base-to-LoRA probe transfer result (`0.943` full-transcript AUROC) shows that LoRA adaptation can preserve a pretrained latent representation while rewiring its behavioral coupling—directly relevant to `BPD`'s decomposition of how adapters/loops route existing vs. newly formed features into behavior.
  - **Probe Hygiene for Looped Geometry:** His cue-masked, cross-domain, valence-flipped linear probe recipe is a clean control template to adopt when probing inter-loop or residual states so classifiers don't overfit to prompt tokens or surface style.
- *Companion methodological note (optional reference):* Montoya, L. M. (2026), *What On-Policy Resampling Does and Doesn't Control For* (`luismmontoya.dev`, Jul 2, 2026) — deploy-symmetric resampling diagnostic, dual-auditor sensitivity check, and retry-budget dropout tracking.

### Entry 2 — Eval Math & Behavioral Distribution Controls

- **Montoya, L. M. (2026).** *When Can Language Models Predict Each Other? Forecasting Another Agent's Next Action in Three Interactive Settings.* Pivotal Research Fellowship Technical Report (v4, Sep 2026). Deterministic environments: [`commons`](https://github.com/lmmontoya-ai/commons), [`ledger`](https://github.com/lmmontoya-ai/ledger), [`forge`](https://github.com/lmmontoya-ai/forge).
- **Core Result:** Measures whether LLM agents actually build target-specific behavioral models vs. self-projecting or relying on role priors by comparing empirical action distributions (JSD, TV, mode agreement against a same-policy sampling noise floor) across frozen snapshots with strict ablations (privileged vs. visibility-matched self-forecast, anonymized public context, shuffled history, self-projection). Across all three environments, **a simple situation-plus-action-count baseline matched or beat LLM action forecasters**, including on new-situation transfer tests.
- **Relevance to `BPD`:**
  - **Eval Math / Trivial-Baseline Discipline:** Strong external citation supporting the principle that behavioral/oversight evals must be benchmarked against simple count/state baselines and same-policy noise floors before claiming emergent modeling or decomposition gains.
  - **Snapshot-Frozen Paired Evaluation:** His two-phase frozen-snapshot harness + onboarding gate (verifying temperature fidelity, no caching, pinned serving) + typed per-agent visibility event logs is a clean methodological reference for reproducible behavior tracing and oversight harnesses.

---

## 2. Excluded Portfolio Items

| Artifact | Status / Venue | Disposition | Reason |
|---|---|---|---|
| *Warm-Starting TTT-E2E* | Manuscript in prep (Georgia Tech) | **Cut (Withdrawn)** | GitHub repo explicitly states *"No results yet: earlier results were withdrawn, see the README."* Do **not** cite. |
| *Disentangling Latent Content & Behavioral Inhibition (Taboo)* | MATS 9.0 application repo | **Cut** | Early application repo with no formal paper. |
| *GLM-5.3-Flash User Conditioning* | Preregistered replication repo (34.4k rows) | **Cut** | Black-box behavioral replication of user-awareness; no internals. |
| *Peer-Reporting Benchmark* | Unfinished WIP repo | **Cut** | Unresolved semantic accuracy and human reviews per README. |
| *GamesBench* | Open-source tool-calling benchmark | **Cut** | Deterministic planning evals (Hanoi, Sokoban), not a paper. |
| *Orchard* | C++ Windows APFS driver | **Hard Cut** | Unrelated systems engineering project. |
