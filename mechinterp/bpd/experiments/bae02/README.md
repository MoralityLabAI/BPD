# BAE-02 — 3050 Cross-Architecture Observer Tournament (CPU Qualification & Custody Package)

**Branch:** `research/bae02-qwen-observer-tournament`  
**Status:** **`REAL_3050_TOURNAMENT_COMPLETE / EXPLORATORY_DEV_ONLY / EVALMATH_PREFLIGHT_BLOCKED`**  
**Full Tournament Executed:** `true` (`holdout_manifest_sealed = true`, `confirmation_authorized = false`, `base_weight_updates = 0`)  
**Scope Disclaimer:** Benign, read-only interpretability evaluation only (`production_safety_claim = false`).

## Factorial Design (`3 Architectures × Matched-Budget Observers`)

| Frozen Checkpoint | LSA Word (`Visits`) | `SAE` (Scaling Monosemanticity) | `BAE` (Visit-Balanced) | `POSITRON` (Obs. Support Only) | Comparison Role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`stock_qwen08b`** (`Qwen/Qwen3.5-0.8B@2fc06364`) | `P4 A4 B4 M4 C8` (`24v`) | ✓ | ✓ (adjacent layers `12–15`) | ✓ (`g_obs >= tau_gram`) | Confounded exposure anchor (`0` Gimme SFT pos) |
| **`30m_q1_ord`** *(banked cost baseline)* | `P4 A4^4 B4^2 M4^2 C8` (`44v`) | ✓ | ✓ (exits `19,27,31,35`) | ✓ (`g_obs >= tau_gram`) | **Clean matched-30M flat arm** |
| **`30m_q2_ord`** *(matched nested arm)* | `P4 ((A4)^2 B4 M4)^2 C8` (`44v`) | ✓ | ✓ (exits `11,15,19,35`) | ✓ (`g_obs >= tau_gram`) | **Clean matched-30M nested arm** |

> **Confound Boundary:** `30m_q2_ord` vs. `30m_q1_ord` is the **only** unconfounded recurrence comparison (identical 610 steps, 29,988,864 cumulative positions, 24 physical blocks, 44 visits `[33L + 11F]`, and physical visit multiplicities). Contrasts involving `stock_qwen08b` confound architecture with 30M Gimme post-training exposure and are tagged `CONFOUNDED_ARCHITECTURE_PLUS_30M_GIMME_POST_TRAINING`.

## Deliverables

| File | Purpose |
| :--- | :--- |
| [`PROTOCOL.md`](PROTOCOL.md) | Factorial design, pinned hashes, confound controls, custody rules, and recovery runbook |
| [`VERDICT.md`](VERDICT.md) | Claim-local verdict, custody trace, CPU qualification & stock-pilot tables, and `HOLD` gate |
| [`checkpoint_gate.py`](checkpoint_gate.py) | Exact SHA-256 / byte / manifest / LSA fingerprint gate & fail-closed GPU lease guard |
| [`cohort_bae02.py`](cohort_bae02.py) | Fresh `BLC-21/23` Stagecraft counterfactual-quad generator (`N_train=96`, `N_dev=64`, `N_holdout=64` digest-only), `BLC-23/24` validator, and disjointness witness |
| [`observers.py`](observers.py) | Matched-budget `SAE` (decoder-norm-weighted L1), `BAE`, `POSITRON` (train-only VJP + `UNKNOWN` abstention), and mandatory controls |
| [`synthetic_bae02_env.py`](synthetic_bae02_env.py) | Three-architecture frozen CPU qualification env (`Q1`/`Q2` bit-identical shared physical blocks, analytic VJP FD err `<= 2e-10`) |
| [`interaction_stats.py`](interaction_stats.py) | Root-level `observer × architecture` interaction contrasts, `MAM-02` 3D frontiers, and unmodified `evalmath_preflight.py` (`bc45006d...`) CLI parity |
| [`fixture_extractor.py`](fixture_extractor.py) | Streamed tamper-evident `.npz` frozen activation extractor + tiny `--stock-pilot` + fail-closed `--live-full` |
| [`run_bae02_cpu_qualification.py`](run_bae02_cpu_qualification.py) | Deterministic CPU qualification runner (`0 MiB` VRAM, ~2.6 s) |
| [`run_bae02_tournament.py`](run_bae02_tournament.py) | Fail-closed full tournament runner (blocks with exit code `2` until all 3 hashes + lease pass) |
| [`recurrent_extract_3050.py`](recurrent_extract_3050.py) | Checkpointed-tail read-only `24v`/`44v` BF16 fixture extractor (`<= 1,554 MiB` VRAM, pre == post SHA-256 verified) |
| [`run_bae02_real_tournament.py`](run_bae02_real_tournament.py) | RTX 3050 CUDA matched-budget observer trainer (`D=1024, r=16`, `0.22%` delta, `N_dev=64` quad-root stats, Holm-25 & Holm-75) |
| [`receipts/real_tournament/`](receipts/real_tournament/) | `full_extraction_summary.json`, `bae02_real_tournament_receipt.json` (seed `1101`), and `bae02_3seed_stability_summary.json` (`1101/2202/3303`) |
| [`test_bae02.py`](test_bae02.py) | 12-test unit, contract & real-receipt invariant suite |
| [`generate_manifest.py`](generate_manifest.py) / [`SHA256SUMS.txt`](SHA256SUMS.txt) | LF, hygiene, exact `evalmath_preflight.py` blob SHA-1, and SHA-256 manifest verifier |

## Reproducibility (CPU Qualification)

```powershell
$env:PYTHONDONTWRITEBYTECODE="1"; $env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"
python mechinterp/bpd/experiments/bae02/run_bae02_cpu_qualification.py
python -m unittest -v test_bae02.py
python mechinterp/bpd/experiments/bae02/generate_manifest.py
```

## Full Tournament Launch Gate (Blocked Until Checkpoints Recovered + Lease Authorized)

Do **not** launch until both `30m_q1_ord` (`00f03ac8...`) and `30m_q2_ord` (`947c2e5b...`) are recovered from Google Drive (`MyDrive/qwen_gimme_02_artifacts/checkpoints/30M/{Q1_ord,Q2_ord}_step610/`), staged on the large external volume, and an exclusive RTX 3050 GPU lease is authorized:

```powershell
python mechinterp/bpd/experiments/bae02/checkpoint_gate.py --require-all --lease-approved <LEASE_ID> `
  --stock-safetensors <STOCK_PATH> --q1-dir <STAGING>/checkpoints/30m_q1_ord --q2-dir <STAGING>/checkpoints/30m_q2_ord
```
