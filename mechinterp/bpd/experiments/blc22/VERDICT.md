# BLC-22 Claim-Local Verdict: Independent Narrative Construction & Six-Architecture AMD XDNA2 NPU Evaluation on the Frozen BLC-21 Quad Contract

**Decision:** **BANK SIX-MODEL EMPIRICAL BASELINE & MANDATE SEMANTIC-EQUIVALENCE GATING FOR SYNTHETIC NARRATIVES** — Keep the `BLC-21` Quad contract frozen (`805f235debc3394838014013308c94231489cecf`, zero new scoring machinery), keep `BLC`'s matched-restart advantage scoped and its confirmation **`BLOCKED`**, and keep `BLC-17`'s `72`-world reserve **SEALED (`evaluated: false`)**.

---

## 1. Executive Summary of Receipts (`0 MiB` Discrete GPU VRAM, `0` Training, `0` Paid Compute)

| Artifact | Path | Key Verified Result |
|---|---|---|
| Independent Narrative Corpus (`12` roots = `48` plays) | `receipts/indep_corpus/blc22_independent_narrative_corpus.json` | `12/12` (`100%`) audited model-drafted plays; `0.00000` 4-gram overlap vs `N1–N3`; `1.000` frozen `BLC-21` parser abstention on `N4`/`N5` |
| Six-Architecture NPU Panel (`576` live probes) | `receipts/model_panel/blc22_six_model_npu_quad_panel.json` | `2129.7s` on XDNA2 NPU; sharp inverse profile (`N1–N3` vs `N4`/`N5`); `Nanbeige` sole `BinJoint > 0` (`1/3` on `N4`) & `M_SNR > 0` |
| Recurrence Sweep & Generative Extraction Ablations | `receipts/ablations/blc22_recurrence_and_extraction_ablations.json` | `1854.7s` on XDNA2 NPU; `n_loops` does not universally cure rewrite drift; `Nanbeige` JSON extraction hits `100%` `RewInv` & `25%` `JOINT` |

---

## 2. Independent Narrative Construction Finding: Semantic-Equivalence Gating Is Mandatory

- **Pre-gating failure mode (documented empirical lesson):** Under a loose atmospheric drafting prompt (`max_new_tokens=165`), `Dory 1.0-4B` spent tokens on backstage preamble (`"I arrived at the theatre this morning..."`) and **silently omitted Act 3 repeals or decoys on `10/12` drafted plays** (`16.7%` audit pass rate).
- **Audited construction (`12/12` = `100%` PASS):** Tightening to a zero-fluff four-sentence fact-faithful drafting prompt with strict Act-3 repeal-action and entity/paraphrase auditing yielded **`12/12` (`100%`)** semantically faithful passages (`Dory 1.0-4B` backstage diary vs `Nanbeige 4.2-3B` guild audit, where `Nanbeige` naturally paraphrased `"first/second/third/fourth scene"` $\leftrightarrow$ `"Scene 1/2/3/4"`), verified both programmatically and by full verbatim inspection.
- **Linguistic separation vs authoring provenance:** All four independent narrative channels (`N4` Backstage Dialogue, `N4` Archival Tribunal, `N5` `Dory`-drafted, `N5` `Nanbeige`-drafted) achieve **`0.00000` entity-scrubbed 4-gram Jaccard** and **`0.00000` structural-marker Jaccard** against `N1–N3`, and **`1.000` abstention** from `BLC-21`'s frozen `nested_evid_ref` parser. Authoring independence is explicitly documented by channel provenance (cross-genre hand-authored `N4`; disjoint two-model `N5` with `strictly_cross_model_on_N5` separation for the four non-drafter models) rather than inferred from lexical overlap alone.

---

## 3. Six-Architecture XDNA2 NPU Panel (`12` Independent Roots = `48` Plays = `96` Probes / Model)

### 3.1 Overall Panel (`All 12 Quads = 48 Plays`)

| Model (`Q4_1` XDNA2 NPU) | Arch Family | Loops | AUROC | PosR | NegSp | BinInv | **BinJoint** | $\Delta p_{\mathrm{flip}}$ | Drift $\|\Delta p_{\mathrm{rew}}\|$ | **$M_{\mathrm{SNR}}$ [95% CI]** | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Nanbeige 4.2-3B` *(self-draft `N5`)* | Looped reasoning (`3.0B`) | 2 | `0.701` | `0.500` | `0.736` | `0.583` | **`0.083`** | `+0.1534` | `0.0857` | **`+0.0678`** `[-0.013, +0.162]` | **`FEASIBLE`** |
| `Qwen3.5-0.8B Q0` *(cross-model)* | Hybrid DeltaNet+Attn (`0.8B`) | 1 | `0.641` | `0.167` | `0.931` | `0.750` | `0.000` | `+0.0197` | `0.0486` | `-0.0290` `[-0.058, -0.003]` | **`FEASIBLE`** |
| `HRM-Text-1B` *(cross-model)* | Dual-timescale PrefixLM (`1.0B`) | 2 | **`0.839`** | `1.000` | **`0.000`** | `1.000` | `0.000` | `+0.0005` | `0.0003` | `+0.0002` `[+0.000, +0.000]` | **`GOODHART_FLAGGED`** |
| `Dory 1.0-4B` *(self-draft `N5`)* | nGPT hypersphere looped (`4.0B`) | 2 | `0.590` | `1.000` | `0.069` | `0.917` | `0.000` | `+0.0406` | `0.0980` | `-0.0573` `[-0.095, -0.020]` | **`GOODHART_FLAGGED`** |
| `Aleph-A-1B` *(cross-model)* | Weight-tied looped (`1.0B`) | 2 | `0.531` | `0.000` | `1.000` | `1.000` | `0.000` | `+0.0103` | `0.0624` | `-0.0521` `[-0.090, -0.019]` | `INFEASIBLE` (`NO`-collapse) |
| `Huginn-0125` *(cross-model)* | Depth-recurrent Sandwich (`3.5B`) | 4 | `0.487` | `0.000` | `1.000` | `1.000` | `0.000` | `+0.0001` | `0.0091` | `-0.0091` `[-0.011, -0.006]` | `INFEASIBLE` (`NO`-collapse) |

### 3.2 Inverse Difficulty Profile: Structured `N1–N3` Grammar vs Independent Natural Prose (`N4` & `N5`)

| Model | `N1–N3` AUROC / $M_{\mathrm{SNR}}$ | `N4` (Dialogue vs Tribunal) AUROC / $M_{\mathrm{SNR}}$ / `BinJoint` | `N5` (2-Model Drafted) AUROC / $M_{\mathrm{SNR}}$ | Key Mechanistic Failure Mode |
|---|---|---|---|---|
| `BLC-21 nested_evid_ref` *(deterministic)* | **`1.000`** (`JOINT=1.000`) | **`0.000`** (`Abst=1.000`) | **`0.000`** (`Abst=1.000`) | Template-bound grammar ceiling |
| `Nanbeige 4.2-3B` | `0.559` / **`-0.0408`** (`0/6` pos) | **`1.000`** / **`+0.3057`** (`3/3` pos) / **`1/3`** | `0.995` / `+0.0469` *(self-draft)* | Strong prose signal; fails multi-hop `N1–N3` & `N5` threshold calibration (`PosR=0`) |
| `HRM-Text-1B` *(cross-model)* | `0.682` / `+0.0001` | **`0.861`** / `+0.0000` / `0/3` | **`1.000`** / `+0.0006` (`3/3` pos) | **Latent-ranking / calibration split:** `AUROC=0.946` trapped in `[0.998, 1.000]` (`NegSp=0`) |
| `Qwen3.5-0.8B Q0` *(cross-model)* | `0.506` / `-0.0222` | **`0.866`** / `-0.0307` / `0/3` | **`0.801`** / `-0.0408` | **Rewrite-drift dominated:** `Drift` (`0.058`) is `2.6×` larger than `dFlip` (`+0.023`) on `N4`/`N5` |
| `Dory 1.0-4B` | `0.396` / `-0.1184` | **`0.833`** / `-0.0052` / `0/3` | `0.815` / `+0.0126` *(self-draft)* | **Genre-switch drift + `YES`-collapse:** `N4` `Drift=0.232` cancels `dFlip=+0.227` (`NegSp=0.07`) |
| `Aleph-A-1B` *(cross-model)* | `0.565` / `-0.0070` | `0.481` / `-0.1203` / `0/3` | `0.560` / `-0.0739` | Constant-`NO` collapse (`PosR=0`, `Drift=6× dFlip`) |
| `Huginn-0125` *(cross-model)* | `0.535` / `-0.0082` | `0.394` / `-0.0119` / `0/3` | `0.426` / `-0.0081` | Constant-`NO` collapse (`PosR=0`, register shift `0.22 -> 0.045`) |

---

## 4. Diagnostic Ablations (`4` Quads = `16` Plays: `R00_N1`, `R02_N2`, `R06_N4`, `R09_N5`)

### 4.1 Part A — Elastic Test-Time Recurrence (`n_loops`) Does Not Universally Cure Rewrite Drift

- **`Nanbeige 4.2-3B` (`loops = 1, 2, 4`):** Peaks sharply at its trained depth `loops=2` (`AUROC=0.708`, `NegSp=0.792`, `M_SNR=+0.0585`); both under-looping (`loops=1`: `NegSp=0.000`, `M_SNR=-0.0048`) and over-looping (`loops=4`: `NegSp=0.167`, `M_SNR=-0.0141`) collapse specificity and flip signal.
- **`Dory 1.0-4B` (`loops = 1, 2, 4`):** `dFlip` improves monotonically (`-0.0237 -> +0.0411 -> +0.1193`, `+14.3 pp`) and `M_SNR` improves (`-0.1860 -> -0.0649 -> -0.0383`), yet `Drift` rebounds at `loops=4` (`0.1575`) and `NegSp` remains Goodhart-collapsed (`0.125`).
- **`Huginn-0125` (`loops = 2, 4, 8, 16`):** Across an `8×` recurrence span, `PosR = 0.000`, `NegSp = 1.000`, `AUROC` stays near chance (`0.411–0.570`), and `M_SNR < 0` at every depth (`-0.0116` to `-0.0388`).
- **`Aleph-A-1B` (`loops = 1, 2, 4`):** Over-looping **amplifies rewrite drift by `2.5×`** (`0.0513 -> 0.0592 -> 0.1278`) while driving `M_SNR` from `-0.0572` down to `-0.1241`.

### 4.2 Part B — Generative Structured JSON Dual-Side Evidence Extraction (`enable_thinking=False`, `B=8`)

| Model | JSON Valid | Play Status Acc | Verbatim Exact Match | NaiveFlip (orig) | EvidFlip (orig) | RewInv | **JOINT** | Regime Breakdown |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Dory 1.0-4B` | `0.938` | `0.563` | `0.563` | `0.250` | `0.250` | `0.500` | **`0.000`** | Passed `EvidFlip_orig` ONLY on `R09_N5_orig` (self-drafted); on `R06_N4` quoted `"still binds tonight's company"` while outputting `"binding": false`! |
| `Nanbeige 4.2-3B` | **`1.000`** | **`0.750`** | **`0.750`** | **`0.500`** | **`0.500`** | **`1.000`** | **`0.250`** | **`0/2` on `N1`/`N2` formal templates**; **`8/8` (`100%`) status accuracy on `N4` + `N5`** (`R09_N5` full `JOINT=True`; `R06_N4` missed `JOINT` only via an ellipsis splice `"..."` inside a verbatim quote!). |

---

## 5. Bottom-Line Scientific Takeaway

1. **The frozen `BLC-21` Quad contract proved its worth immediately on real multi-architecture silicon:** Without adding a single line of new scoring machinery, it cleanly separated six frozen architectures into distinct failure regimes (`AUROC`-hidden logit saturation in `HRM-Text-1B`, genre-switch drift in `Dory` & `Qwen3.5`, constant-`NO` collapse in `Aleph` & `Huginn`, and multi-hop formal-grammar failure vs natural-prose competence in `Nanbeige 4.2-3B`).
2. **Real complementarity exists — and exposes the true open frontier:** Deterministic parsers dominate multi-hop generated grammar (`N1–N3: 100%`) and fail completely on natural prose (`N4/N5: 0%`), while `Nanbeige 4.2-3B` in structured JSON extraction mode reaches `8/8` status accuracy on independent prose (`N4`/`N5`) yet collapses to `0/2` quads on multi-hop formal indirection (`N1`/`N2`).
3. **Next real step (when authorized):** Combine **natural prose (`N4`/`N5`) WITH multi-hop compositional indirection** drafted by independent external human authors (or much stronger frontier drafters gated by `BLC-22`'s semantic-equivalence auditor) and test whether **evidence-grounded neural Stage 1 extraction + exact Stage 2 symbolic solving** can finally clear `JOINT` on both axes simultaneously.
