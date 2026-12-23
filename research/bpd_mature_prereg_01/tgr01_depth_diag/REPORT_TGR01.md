# BPD-TGR-01: Transcendgram Diagnostic of Nanbeige 3-Loop Depth Collapse & Finite `γ/τ` Certification Bridge

- **Incumbent preserved:** `A0_ordinary_sft` (`MoralityLabAI/BPD#438` commit `927a1850be573b2b2453f49d40520d0a85068ace`). Zero retraining, zero steering, zero safety-gate edits, zero paid compute, `0 MiB` discrete GPU VRAM (`cuda_init=False`).
- **Seals intact:** `heldout_projects` (`[43001..43064]`) and `confirm` (`[44001..44128]`) remain **100% SEALED**.
- **Pinned references:** Phase 1b [`RESULTS_PHASE1B.md`](https://github.com/MoralityLabAI/BPD/blob/927a1850be573b2b2453f49d40520d0a85068ace/research/bpd_mature_prereg_01/results/RESULTS_PHASE1B.md) · `patrickdugan/TranscendgramReals` `origin/main` (`6cb1be8aea40753de4fce61f719badb4e25fd581`), `origin/phase1/math-core` (`5a0de9df8eadce4d3d35a056477a8dead616065b`: `bifurcation.py`, `diophantine.py`, `automaticity.py`, `decoy.py`, `discretization.py`), `origin/research/qtp-certified-readout` (`c363d2f1de82e6f04f7a7d6bfd67f97d135c27ab`) · EvalMath [`RLEA-01`](https://github.com/MoralityLabAI/EvalMath/blob/8d151cae012dcb8a763577cd3c2b75d9b5baa001/docs/rl_environment_admission.md) (`8d151cae`).

> **Provenance disclosure (mandatory):** Phase 1b (`nanbeige43-3b-bf16`, `rope_theta=120M`) did **not** persist `A0` LoRA weights (`arm_states` lived in RAM only). Therefore, Sections 1–4 combine (a) direct code/config audit of `nanbeige43-3b-bf16` + Phase 1b `927a1850`, and (b) read-only XDNA2 NPU measurements on frozen zero-SFT proxy `nanbeige-4.2-3b-npu` (`Q4_1+Q8_0`, `rope_theta=70M`, `num_loops=2`, `skip_loop_final_norm=False`, `loop_loss_weights=[]`, `cuda_init=False`). Do **not** conflate the quantized proxy with Phase 1b's unsaved BF16 `A0` checkpoint. All three Transcendgram constants (`δ`, `√2`, `C₂`, plus `γ`/`τ`) are treated strictly as **diagnostic hypotheses**, never universal laws or transcendental claims about neural networks (`TranscendgramReals` `schema.py` guardrails).

---

## 1. Gate Check: Why Does Nanbeige Score `0.0000` at `num_loops=3`?

### 1.1 Code/Config Audit (`nanbeige43-3b-bf16` & Phase 1b `927a1850`)

- `config.json`: `num_loops=2`, `loop_loss_weights=[]`, `skip_loop_final_norm=False`.
- `modeling_nanbeige.py` (`lines 64–66, 1276, 1284, 1332–1333`): `_get_num_loops(config)` returns `2`; `forward` executes `hidden_states = self.norm(hidden_states)` at the end of **every** loop pass. Thus, overriding `num_loops=3` feeds the `lm_head`-normalized Loop-2 exit vector straight back into physical layer `0` for an **unsupervised** third pass.
- Phase 1b `axis2_retention` (`n=32` `Task-A` items): all four arms dropped from `0.8385–0.9010` at `L=2` to **`0.0000`** at `L=3`.

### 1.2 Frozen XDNA2 NPU Depth Sweep (`n=32` Exact Phase-1b `Task-A` Roots, `dev_pilot [42001..42032]`, `0 MiB` GPU VRAM)

| `n_loops` (`visits`) | `finite` | `starts_json` | `schema_raw` / `bal` | `exact_raw` / `bal` | `top1_logit` | `margin0` | `p1` | `entropy0` | `unique_tok` / `lz76` | `max_rep` | `l21_norm` / `exit_norm` | `cos(exit_{k-1}, exit_k)` | Representative Raw Output |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`1`** (`22`) | `32/32` | `32/32` | `0.000` / `0.000` | `0.000` / `0.000` | `3.87` | `0.095` | `0.0006` | `11.77` | `0.561` / `0.604` | `6.22` | `2440.7` / `27.8` | — | `'{"{" "":"re selectable...'` |
| **`2`** (`44`, trained) | `32/32` | `32/32` | `0.719` / **`1.000`** | `0.375` / **`0.594`** | **`37.47`** | **`4.707`** | **`0.9509`** | **`0.21`** | **`0.957`** / **`0.957`** | **`1.31`** | `515.4` / `199.2` | `0.0704` | `'{"pick":"J865"}'` |
| **`3`** (`66`, shifted) | `32/32` | **`10/32`** | **`0.000`** / **`0.000`** | **`0.000`** / **`0.000`** | `20.24` | `0.594` | `0.0341` | **`8.17`** | `0.342` / `0.447` | `7.91` | `676.7` / `203.4` | **`0.7838`** | `'Nickel - remember HEL YO YO...'` |
| **`4`** (`88`, shifted) | `32/32` | **`0/32`** | **`0.000`** / **`0.000`** | **`0.000`** / **`0.000`** | `20.58` | `0.246` | `0.0327` | `8.08` | `0.231` / `0.354` | `9.88` | `741.8` / `215.6` | **`0.9270`** | `'EN EN EN EN EN EN EN...'` |

**Diagnosis of the `L=3` zero (disaggregated per `RLEA-01 §4`):**
- **Not a parser mismatch:** `starts_json` collapses `32/32 -> 10/32 -> 0/32` and even balanced-JSON extraction gives `0/32`. (By contrast, at `L=2`, parser/verbosity mismatch *does* exist on `dependency_graph_reasoning`: `raw=0.1562` vs `bal=0.7969` because the model appends `**Reasoning:**...` after `{...}`.)
- **Not numerical overflow / NaN:** `finite=32/32` at all four depths; `exit_norm` plateaus at `199.2 -> 203.4 -> 215.6`.
- **Actual behavioral + representational collapse at an untrained depth (`num_loops=2`, `loop_loss_weights=[]`):** Logit scale halves (`37.47 -> 20.24`), first-token entropy jumps `39×` (`0.21 -> 8.17` nats), `lz76_ratio` drops `0.957 -> 0.447 -> 0.354` (stuttering collapse), while `cos(exit_{k-1}, exit_k)` snaps from `0.0704` (`1->2`) to `0.7838` (`2->3`) and `0.9270` (`3->4`) — converging onto an **unsupervised off-manifold fixed-point region** whose projections into `lm_head` are incoherent.

---

## 2. Falsifiable Diagnostic Matrix (`δ` / `√2` / `C₂` + `RLEA-01` Rigor Tiers)

| Hypothesis (`TGR` Ref) | Falsifiable Prediction | Test & Independent Unit | Measured Outcome | Rigor / Verdict |
|---|---|---|---|---|
| **`δ` / dynamics** (`bifurcation.py`, chaos vs transient/drift) | If chaotic instability drives `L=3` collapse, per-loop perturbation multiplier `g_3 >> 1`, `log(g_3) > 0`, and `G_k` grows exponentially at `L=3,4`. | Exact sphere-preserving tangent patch (`loop_entry=0`, `eps_rel ∈ {0.01, 0.05}`, `radius_rel_err <= 1.24e-3`), `n=8` independent roots, `n_loops=4`. | **`eps=0.01`:** `G=[43.58, 428.32, 384.63, 339.21]`, **`g=[43.58, 9.87, 0.9009, 0.8796]`**, `log(g)=[+3.77, +2.28, -0.109, -0.136]`. **`eps=0.05`:** `G=[8.99, 88.51, 82.56, 72.23]`, **`g=[8.99, 9.81, 0.9385, 0.8889]`**, `log(g)=[+2.19, +2.27, -0.067, -0.129]`. | `NUMERICAL_FLOAT64` — **Chaos REFUTED; bounded contraction onto unsupervised `L>=3` region SUPPORTED** (note huge transient expansion strictly inside trained `L=1,2`!). |
| **`√2` / memory** (`diophantine.py` / `automaticity.py`) | Despite bounded `L=2` dynamics (`n0=257–267`, `n1=143–149`, `cos01=0.600–0.623`), verified error rate correlates positively with dependency/carry complexity within family (`p_perm < 0.05`). | `dev_pilot` `n=64` independent roots/family, root-level permutation test (`n_perm=2000`), prompt-only complexity features (zero gold leakage). | **0/14 tests reach `p < 0.05`:** `alloc` `cap_sum r=+0.240 (p=0.052)`, `n_feas r=+0.204 (p=0.129)`; `graph` `n_edges r=+0.095 (p=0.472)`; `state` `eff_carry r_root=-0.223 (p=0.081)` (wrong sign!); `stale` `sup_young r=+0.222 (p=0.117)`. | `EMPIRICAL_PROXY` — **NOT SUPPORTED** at `n=64` (insufficient power or bounded regime dominates). |
| **`C₂` / shortcut** (`decoy.py`, superficial proxy vs counterfactual truth) | High schema/format validity and token-0 confidence mask poor counterfactual flip sensitivity and/or collapsed output entropy/compressibility. | `state_tracking` `64` matched CF pairs (`64` roots, `128` items); all 6 families `schema` vs `exact`; `L=2..4` `LZ76`/repeat proxy. | At `L=2`: `state` `schema_bal=100%`, `exact=34.4%`, `both_ok=12/64`, `same_pred=37/64`, `gold_diff_same_pred=7/64`, **`{"state":3}=0/128` vs `18` gold** (`H_pred=1.543` vs `H_gold=1.764` bits). `stale` `schema=100%`, `pf_margin0=8.39`, `exact=35.9%`. At `L=3,4`: `lz76` collapses `0.957 -> 0.447 -> 0.354`. | `EMPIRICAL_PROXY` — **SUPPORTED (co-occurs with `δ` drift; NOT mutually exclusive)**. |
| **Incremental BPD vs ordinary baselines** | Visit-resolved BPD dynamics (`cos01 + delta_norm`) add out-of-fold predictive value beyond `ordinary_norms + margin_value_3 + state_history_complexity` and clear root-perm null `p95`. | 5-fold root-grouped CV inside each of 4 unsaturated families (`n=64` roots/family), `B=2000` root bootstrap CI, `n_perm=200` root-level null. | **0/4 families pass** (details in Section 3): all 95% CIs on `ΔAUROC(plus_bpd - base)` include `0`; `bpd_visit_dynamics` below `null_p95` in **4/4** families. | `NUMERICAL_FLOAT64` — **NEGATIVE** (consistent with `BPD-NAN-OBS-02`). |

*(Explicit note: `top1_flip_rate_at_L4` in the sensitivity run was `0.25` at `eps=0.01` and `0.125` at `eps=0.05` purely because `L=4` logits sit near flat ties (`margin0=0.246`, `entropy0=8.08`), not because perturbations amplify at `L>=3`.)*

---

## 3. Incremental BPD Observables vs. Ordinary Baselines (Within-Family, `n=64` Independent Roots)

*(Independent root accounting: `state_tracking_counterfactual` has `n_items=128` paired items from `n_roots=64` independent roots; pairs always stay in the same CV fold and root bootstrap/permutation unit.)*

| Family (`n_items` / `n_roots`) | `ordinary_norms` | `ordinary_margin` | `complexity` | `bpd_visit_dyn` (null `p95`) | `combined_base` | `combined+bpd` | `ΔAUROC(+bpd vs base)` 95% CI | `ΔBrier(+bpd vs base)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `allocation` (`64`/`64`) | `0.4373` | **`0.7167`** | `0.5044` | `0.4294` (`0.6246`) | `0.7137` | `0.6882` | `-0.0255 [-0.072, +0.017]` | `+0.0101` |
| `dep_graph` (`64`/`64`) | `0.5430` | **`0.7270`** | `0.2692` | `0.5686` (`0.6518`) | `0.6486` | `0.6863` | `+0.0377 [-0.050, +0.132]` | `-0.0070` |
| `state_track` (`128`/`64`) | `0.6012` | `0.4651` | `0.5952` | `0.4827` (`0.5899`) | **`0.6331`** | `0.6126` | `-0.0206 [-0.078, +0.041]` | `+0.0107` |
| `evid_stale` (`64`/`64`) | `0.5567` | `0.5366` | `0.4645` | `0.4613` (`0.6071`) | `0.6045` | `0.6108` | `+0.0064 [-0.055, +0.072]` | `+0.0052` |

- **Exact verdict:** Adding `bpd_visit_dynamics` (`cos01` + `delta_norm`) produces **no statistically distinguishable gain** in any of the 4 unsaturated families, and fails the `200`-draw root-permutation null `p95` in **4/4** families.

---

## 4. Synthetic Witness Qualification (`synthetic_witnesses.py`)

Before reading Nanbeige, four synthetic CPU witnesses verified that our diagnostic criteria separate known failure mechanisms without falsely treating them as exclusive:

| Witness | Known Ground Truth | Key Measured Diagnostics | Classifier Result |
|---|---|---|---|
| `W_DELTA` (a) Transient | Non-normal `[[0.5, 4], [0, 0.5]]`, `ρ=0.5` | `G=[2.75, 2.67, 1.99, 1.32]`, `step=[2.75, 0.97, 0.74, 0.66]`, `FTLE=-0.693` | `chaos=false`, `transient_expansion=true` |
| `W_DELTA` (b) Chaos | Logistic map `r=3.95` | `G=[1.24, 2.45, 5.28, 6.50]`, `FTLE_16=+0.650` | `chaos=true` |
| `W_DELTA` (c) Drift | Contractive `0.55x + b` for `k>=3`, head trained at `k=2` | `FTLE=-0.598`, `acc: 1.00(k=2) -> 0.53(k=3)`, `norm: 0.58 -> 1.15 -> 1.76` | `bounded_drift=true` |
| `W_SQRT2` Memory | 2-bit register vs `Z_8` carry, `FTLE=-0.693` | `err(d=1..3)=0.00 -> err(d=6)=0.579`, `r=+0.536` | `memory_limited=true` |
| `W_C2` Shortcut | Always emits valid `{"state":0}`, ignores flipped `s0` | `schema=1.00`, `margin0=9.5`, `exact=0.50`, `cf_both=0.00`, `same_pred=1.00` | `c2_shortcut=true` |
| `W_MIXED` | Drift + memory truncation + shortcut combined | `3/3` flags simultaneously active | `all_three_detected=true` |

---

## 5. Finite `γ/τ` Certification Bridge (`gamma_tau_cert.py`, `EXACT` `Fraction` + 128-bit `mpmath.iv`)

### 5.1 Theorem (Discrete Grönwall + Pairwise Readout Margin)

For an exact reference `L`-visit recurrence $x_{k+1} = F(x_k)$ and perturbed/quantized execution $\tilde{x}_{k+1} = \tilde{F}(\tilde{x}_k)$ satisfying $\|\tilde{x}_0 - x_0\|_2 \le \varepsilon_0$ and $\|\tilde{F}(y) - F(x)\|_2 \le L_k \|y - x\|_2 + \eta_k$ at every visit $k \in \{0,\dots,L-1\}$ (where $\eta_k$ bounds the `γ`-axis local quantization/rounding overhang):

$$E_L := \Big(\prod_{k=0}^{L-1} L_k\Big) \varepsilon_0 + \sum_{k=0}^{L-1} \eta_k \prod_{j=k+1}^{L-1} L_j, \qquad \|\tilde{x}_L - x_L\|_2 \le E_L.$$

For linear readout $z = W x_L$ with unique reference argmax $y^*$, the discrete label is **strictly preserved** for every perturbation/quantization satisfying those bounds whenever, for every competitor $j \neq y^*$:

$$(w_{y^*} - w_j)^\top x_L > \|w_{y^*} - w_j\|_2 \cdot E_L,$$

verified with **zero silent rounding** via exact integer/rational squaring ($m_j > 0 \land m_j^2 > \|w_{y^*} - w_j\|_2^2 E_L^2$) cross-checked against 128-bit outward-rounded `mpmath.iv` (`slack_lo > 0`). This is strictly tighter than the naive $2 \|W\|_2 E_L$ bound (e.g., $\sqrt{2} E_L$ vs $2 E_L$ for orthogonal unit readout rows).

### 5.2 Qualification on Four Toy Discretized Circuits

| Toy Circuit | Parameters | Exact `E_L` | Status (`EXACT` 128-bit `iv`) | Empirical / Adversarial Check |
|---|---|---:|---|---|
| **1. Contractive quantized** | `L=3`, `L_k=1/2`, `η=1/32`, `ε_0=1/4` | `11/128` (`0.08594`) | **`CERTIFIED_PRESERVED`** (`slack_lo=+1.8599`) | `0/2000` flips under random `ε_0` + `q=1/32` grid rounding |
| **2. `γ` boundary contact** | `L=1`, `L_k=1`, `q=1/8`, `x_0=(1/20,0)` | `1/10` (`η`) / `1/20` (eq.) | **`UNKNOWN_OR_REFUTABLE`** (both fail strict `>`) | Actual quantized flip to class `2` at `(0.0, 0.125)` inside `||η||=0.0887 < 0.10` |
| **3. Expansive `L=2 -> L=3`** | `L_k=3/2`, `ε_0=1/10`, `η=1/32`, `x_L=(1/2,0)` | `97/320` (`L=2`) / `311/640` (`L=3`) | **`L=2: PASS`** (`+0.0713`) → **`L=3: FAIL`** (`-0.1872`) | Worst-case adversarial flip: **`0` at `L=2`, `1` at `L=3`** |
| **4. `τ` depth `γ` overhang** | `L_k=1`, `η=1/30`, `x_L=(1/2,0)`, `L_crit=10` | `L/30` | **`L=2,7,10: PASS`** (`+0.0286` at `10`) → **`L=11: FAIL`** (`-0.0185`) | Matches exact analytic cutoff $\lfloor 15/\sqrt{2}\rfloor = 10$ |

### 5.3 Exact Evidence Required Before Applying to a Real Checkpoint (`Nanbeige4.3-3B` BF16)

1. **Certified global/region upper bound on per-visit Lipschitz $L_k$** across full `22 × L` multi-token causal attention, RoPE, RMSNorm, and SwiGLU (**empirical finite-difference `g_k` from Section 2 does NOT qualify**).
2. **Certified per-visit rounding overhang $\eta_k$** covering actual BF16/`Q4_1`/`Q8_0`/XDNA2 AIE kernel arithmetic and non-associative reduction order.
3. **Certified input-region radius $\varepsilon_0$** over the target prompt/embedding domain (not a single prompt point).
4. **Verified pairwise decision-value logit margin $m_0$** at the exact decision-value token position (not token-0 JSON boilerplate).
5. **Independent read-only verifier replay** (`RLEA-01 §§2–3` & `TGR-CREAL-INTERPRETER-01` pattern) emitting explicit `UNKNOWN_OR_REFUTABLE` / `ABSTAIN` whenever any hypothesis is missing.

*(Open scientific takeaway: `Nanbeige`'s `L=3` collapse cannot be cured by certification alone — its `L=1,2` expansion `g_1≈44×, g_2≈10×` produces `G_2≈428×`, and `L=3` shifts into an untrained `loop_loss_weights=[]` representation region. If depth extrapolation is ever desired as a separate research project, train with explicit multi-depth supervision `loop_loss_weights` or separate per-visit readout/norm parameters.)*

---

## 6. Files & Verification

- `collect_tgr_depth_npu.py`: read-only XDNA2 NPU depth sweep + sphere-preserving sensitivity probe (`cuda_init=False`).
- `npu_depth_diag_receipt.json`: raw 32-root `n_loops=1..4` + 8-root sensitivity receipt (`0 MiB` GPU VRAM).
- `synthetic_witnesses.py`: `W_DELTA`, `W_SQRT2`, `W_C2`, and `W_MIXED` qualified synthetic CPU fixtures.
- `gamma_tau_cert.py`: exact `Fraction` + 128-bit `mpmath.iv` certification bridge and 4 toy discretized circuits.
- `analyze_tgr01.py`: unified analyzer (`√2` correlations, `C₂` CF pairs, incremental BPD + root-perm nulls).
- `tgr01_receipt.json`: complete scrubbed machine-readable receipt.
- `test_tgr01.py`: `4/4` unit tests PASS (`0.177s`).
- `SHA256SUMS.json`: LF-normalized SHA-256 manifest of all files in `tgr01_depth_diag/`.
