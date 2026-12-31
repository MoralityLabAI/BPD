# NANBEHOLDER-QUAL-01 — 10.5M CentiBeige Qualification Report

## 1. Split Integrity & Hardware Telemetry

- **Corpus:** `59` SHA-256-verified shards from `NPU-OVERNIGHT-01` (`10,500,504` total visits; deduplicated root-disjoint SSL bank: `train=8,213,406` visits [`0..43`], `val=1,016,568` [`44..49`], `test=1,020,678` [`50..58`]).
- **Root-Disjoint Verification:** `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0` (causal pairs: `train=2137`, `val=270`, `test=244`).
- **Strict Pass-0 Causality:** All contraction-vs-diversity gating models see strictly visits `0..2` (`p0_B07, p0_B14, p0_B22_norm`) on tokens `<= dec_pos` — zero Loop-1 visits or post-decision tokens.
- **GPU / VRAM Budget (`vramorama`):** Device `NVIDIA GeForce RTX 5080 Laptop GPU`; `Small-3M` peak VRAM **`446 MiB`**, `Beholder-50M` peak VRAM **`942 MiB`** (`<= 4,608 MiB` lease, `0` OOM/spill); wall time `229.0 min`, `$0.00` paid compute.

## 2. Self-Supervised Pretraining Fit on Held-Out Root-Disjoint Test Shards

| Observer | Unique Params | Visits Exposed | Peak VRAM | Test Masked Wire-32 `R²` | Test Masked Sidecar-2 `R²` | Test Next-Visit Delta-32 `R²` |
|---|---:|---:|---:|---:|---:|---:|
| `Beholder-Small-3M` (`P2(R6)^2 C2`) | 3,288,572 | 11,059,200 | 446 MiB | **0.4983** | **0.0695** | **0.8210** |
| `Beholder-50M` (`P2(R6)^2 C2`) | 49,710,392 | 7,372,800 | 928 MiB | **0.9367** | **0.7626** | **0.8210** |

## 3. Root-Disjoint Held-Out Test Results (`100%` Train Causal Labels, Deconfounded vs `FLOOR_EnvID_6bit`)

| Comparator | Params | Training Mode | Test Sel Acc | Δ vs Vanilla | **Δ vs `ENV_ID` Floor** | Within-Env Mean `r(Δmargin)` | Within-Env Mean `r(ΔH)` | Flip AUROC |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `BASE_Vanilla` | 0 | — | 35.25% | +0.00pp | -4.10pp | — | — | — |
| `BASE_AlwaysEBR` | 0 | — | 37.70% | +2.46pp | -1.64pp | — | — | — |
| **`FLOOR_EnvID_6bit`** (mandatory floor) | 6 | — | **39.34%** | +4.10pp | **+0.00pp** | — | — | — |
| `Ridge_Pass0` | 113 | Decision-tok Pass-0 | **39.34%** | +4.10pp | **+0.00pp** | +0.224 | +0.382 | 0.923 |
| `Small_3M_Scratch` | 3,288,572 | Scratch (0 SSL) | **39.34%** | +4.10pp | **+0.00pp** | +0.229 | +0.488 | 0.908 |
| `Small_3M_FrozenSSL` | 3,288,572 | 10.5M SSL Frozen | **39.34%** | +4.10pp | **+0.00pp** | +0.121 | +0.433 | 0.901 |
| `Small_3M_Pretrained10M` | 3,288,572 | 10.5M SSL + FT | **39.62%** | +4.37pp | **+0.27pp** | +0.324 | +0.558 | 0.927 |
| `Beholder_50M_Scratch` | 49,710,392 | Scratch (0 SSL) | **39.34%** | +4.10pp | **+0.00pp** | +0.138 | +0.297 | 0.909 |
| `Beholder_50M_FrozenSSL` | 49,710,392 | 10.5M SSL Frozen | **39.55%** | +4.30pp | **+0.20pp** | +0.135 | +0.381 | 0.945 |
| `Beholder_50M_Pretrained10M` | 49,710,392 | 10.5M SSL + FT | **39.55%** | +4.30pp | **+0.20pp** | +0.298 | +0.447 | 0.923 |

## 4. Label-Efficiency Curve (`10% / 25% / 50% / 100%` of Train Causal Labels -> Untouched Test)

| Label Budget (`N_train`) | `Ridge_Pass0` | `Small_3M_Scratch` | `Small_3M_Pretrained10M` | `Beholder_50M_Pretrained10M` |
|---|---|---|---|---|
| `10pct` (`213`) | r(dM)=+0.055, r(dH)=+0.182, Sel=39.48% | r(dM)=-0.028, r(dH)=+0.040, Sel=39.07% | r(dM)=+0.093, r(dH)=+0.368, Sel=39.21% | r(dM)=+0.059, r(dH)=+0.289, Sel=39.34% |
| `25pct` (`534`) | r(dM)=+0.117, r(dH)=+0.266, Sel=39.48% | r(dM)=+0.045, r(dH)=+0.129, Sel=39.34% | r(dM)=+0.150, r(dH)=+0.443, Sel=39.62% | r(dM)=+0.038, r(dH)=+0.373, Sel=39.34% |
| `50pct` (`1069`) | r(dM)=+0.168, r(dH)=+0.342, Sel=39.48% | r(dM)=+0.113, r(dH)=+0.146, Sel=39.34% | r(dM)=+0.316, r(dH)=+0.489, Sel=39.48% | r(dM)=+0.016, r(dH)=+0.409, Sel=39.75% |
| `100pct` (`2137`) | r(dM)=+0.224, r(dH)=+0.382, Sel=39.34% | r(dM)=+0.229, r(dH)=+0.488, Sel=39.34% | r(dM)=+0.324, r(dH)=+0.558, Sel=39.62% | r(dM)=+0.298, r(dH)=+0.447, Sel=39.55% |

## 5. Per-Environment Contraction-vs-Diversity Test Breakdown

| Environment | Test `N` | Vanilla | Always-EBR | `ENV_ID` Floor | Small-3M SSL `r(ΔM)/r(ΔH)` | Beholder-50M SSL `r(ΔM)/r(ΔH)` | 50M Sel(dM) Acc |
|---|---:|---:|---:|---:|---|---|---:|
| `stagecraft` | 55 | 50.91% | 67.27% | 67.27% | +0.722 / +0.760 | +0.602 / +0.445 | 67.27% |
| `theysing` | 43 | 18.60% | 13.95% | 18.60% | +0.846 / +0.596 | +0.732 / +0.592 | 18.60% |
| `prime_envs` | 43 | 39.53% | 37.21% | 37.21% | +0.211 / +0.413 | +0.300 / +0.116 | 37.21% |
| `retrieval_compaction` | 19 | 5.26% | 15.79% | 15.79% | +0.155 / +0.421 | +0.112 / +0.369 | 15.79% |
| `annotation` | 39 | 53.85% | 48.72% | 53.85% | -0.113 / +0.395 | -0.175 / +0.410 | 55.13% |
| `accounting` | 45 | 24.44% | 24.44% | 24.44% | +0.121 / +0.760 | +0.214 / +0.747 | 24.44% |
