# BLC-22 Design & Provenance Note: Independent Narrative Construction & Multi-Architecture Evaluation on the Frozen BLC-21 Quad Contract

**Foundation Freeze Pin:** `BLC-21 @ 805f235debc3394838014013308c94231489cecf` (`stagecraft.cb22_evalmath_handoff.v2`, `handoff_sha256 = f43a4668982e0a2e8b677f7661c5848ebfd6a2023fcd05746e9b4f2cbbd2336d`)  
**Frozen Contract Policy:** **Zero new scoring machinery.** `BLC-22` imports `BLC-21`'s exact Quad metrics (`PosRec`, `NegSp`, `AUROC`, `BinFlip`, `BinInv`, `BinJoint`, $\Delta p_{\mathrm{flip}}$, $|\Delta p_{\mathrm{rewrite}}|$, $M_{\mathrm{SNR}}$, Anti-Goodhart Gate, and independent-root bootstrap CIs) verbatim and applies them directly to independent narrative construction and a six-architecture local AMD XDNA2 NPU model panel (`0 MiB` discrete GPU VRAM, `0` training, `0` paid compute).

---

## 1. Honest Separation of Linguistic Separation vs Independent Authoring Provenance

In `BLC-21`, entity-scrubbed 4-gram Jaccard (`0.00000`) and structural-marker Jaccard (`0.00000`) proved **strong linguistic separation** between `N1–N3` and `N4`, but did **not** by themselves establish independent authorship. `BLC-22` addresses this directly via **explicit authoring-channel provenance** alongside linguistic-separation audits across `12` fresh independent roots (`48` plays, `0` overlaps with `BLC-17`'s unopened `72`-world reserve):

1. **Structured Generated-Grammar Anchor (`N1–N3`, `6` Quads = `24` plays):** Reuses `BLC-21`'s exact `N1` (`C3×C1`), `N2` (`C2×C3`), and `N3` (`C2×C1`) nested templates verbatim as a continuity control.
2. **Cross-Genre Independent Narrative Construction (`N4_dialogue_vs_tribunal`, `3` Quads = `12` plays):**
   - `orig`: **Multi-speaker Backstage Rehearsal Dialogue** (`STAGE MANAGER`, `DRAMATURG`, `ASSISTANT`) — conversational playscript where constraints, witness impeachment, and Act 3 repeals unfold across turns (`0.00000` entity-scrubbed 4-gram overlap against `N1–N3`).
   - `rewrite`: **Archival Guild Tribunal Minutes** — third-person parliamentary committee disposition (`0.00000` 4-gram overlap against `N1–N3`, `0.06142` against Backstage Dialogue).
   - *Honest provenance scope:* Both `N4` registers were authored as clean hand-written cross-genre templates disjoint from `N1–N3` and `BLC-21`'s epistolary/legal templates; external human-writer crowdsourcing remains an open future phase.
3. **Live Two-Model Cross-Drafted Neural Prose (`N5_model_drafted_dory_vs_nanbeige`, `3` Quads = `12` plays):**
   - `orig` (`6` plays): Generated live on AMD XDNA2 NPU by **`Dory 1.0-4B`** (`enable_thinking=False`, backstage diary register) from pure abstract continuity facts (zero Stagecraft templates).
   - `rewrite` (`6` plays): Generated live on AMD XDNA2 NPU by **`Nanbeige 4.2-3B`** (`enable_thinking=False`, guild audit register) from the same abstract facts (`Nanbeige` spontaneously paraphrased ordinal scene phrases `"first/second/third/fourth scene"` into `"Scene 1/2/3/4"` and `"remains binding"` into `"leaving ... binding"`!).
   - **Mandatory Semantic-Equivalence Gate (Key Construction Finding):** Under an initial loose atmospheric drafting prompt, `Dory 1.0-4B` spent token budget on introductory prose (`"I arrived at the theatre this morning..."`) and **literally omitted Act 3 repeals or decoys on `10/12` plays** (`16.7%` audit pass rate). Tightening to a zero-fluff 4-sentence fact-faithful drafting prompt raised the audited pass rate to **`12/12` (`100%`)**, verified both programmatically and by direct verbatim inspection of every single passage in `blc22_independent_narrative_corpus.json`. This proves **automated + inspectable semantic-equivalence gating is mandatory whenever language models synthesize reasoning benchmarks**.
   - **Cross-Model Blinding:** On `N5`, the four architectures sharing zero weights/tokenizers with either drafter (`Huginn-0125`, `HRM-Text-1B`, `Aleph-A-1B`, `Qwen3.5-0.8B Q0`) are strictly **cross-model evaluated**; `Dory` and `Nanbeige` carry explicit `self_drafter_disclosure` flags on `N5`.
   - **Frozen Deterministic Reference Check:** `BLC-21`'s `100%` `N1–N3` ceiling parser (`nested_evid_ref`) achieves **`0.000` transfer (`1.000` abstention)** on all `24` `N4` and `N5` plays.

---

## 2. Six-Architecture Evaluation Panel (`0 MiB` GPU VRAM)

`BLC-22` evaluates six genuinely distinct frozen neural architectures already converted to XDNA2 Q4_1 (`576` live probes across `12` independent roots, read-only):
- **Looped Reasoning LLMs (`3–4B`):** `Nanbeige 4.2-3B` (`3.0B`, `n_loops=2`), `Dory 1.0-4B` (`4.0B` nGPT hypersphere, `n_loops=2`)
- **True Depth-Recurrent Latent LM:** `Huginn-0125` (`3.5B` SandwichBlock Prelude-Core×R-Coda, `n_loops=4` main + `{2, 4, 8, 16}` ablation)
- **Dual-Timescale Hierarchical Recurrent PrefixLM:** `HRM-Text-1B` (`1.0B`, `H=2, L=2`, bidirectional prefix attention)
- **Weight-Tied Looped Transformer:** `Aleph-A-1B` (`1.0B`, `14` physical blocks, `n_loops=2` + `{1, 2, 4}` ablation)
- **Hybrid Linear + Full-Attention Control:** `Qwen3.5-0.8B` (`0.8B` stock `Q0`, GatedDeltaNet + FullAttn)

---

## 3. Scoped Boundaries (Preserved from BLC-21)

- `BLC`'s matched-restart advantage (`+14.3 pp` overall, `+22.5 pp` `K=4`) remains strictly scoped and its `EvalMath` confirmation **`BLOCKED`**; `BLC-17`'s `72`-world reserve remains **unopened (`evaluated: false`)**.
- **No overlap with Nietzsche's Key:** Purely computational/provenance evaluation across models, narrative registers, and test-time loop depth — never latent representation stability across recurrent visits.
