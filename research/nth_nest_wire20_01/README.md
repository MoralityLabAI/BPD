# `NTH-NEST-WIRE20-01`: $N$-th Degree Nesting Architectures & `Wire-20` (`20 B`) / `Wire-2.0` (`72 B`)

Unified mathematical formalization, CPU-first $N$-th degree nesting benchmark (`N = 1..4`), and 5-real-bank `Wire-20` / `Wire-2.0` evaluation synthesizing December 26–30, 2026 mathematics across `TranscendgramReals`, `BPD`, `Compactification-Theory`, and `DataGoblin`.

## Directory Layout

| Path | Role & Verification Status |
|---|---|
| [`REPORT.md`](REPORT.md) | Master technical synthesis unifying all 4 pillars & falsifiable predictions `P1–P6` |
| [`VERDICT.md`](VERDICT.md) | Terse epistemic verdict (Tier 1 Kernel-Verified, Tier 2 Empirical, Tier 3 Banked Negatives & Governance) |
| [`CROSSWALK.md`](CROSSWALK.md) | Git-SHA-pinned lineage across `21` commits (`378` prior public / `798` total Lean 4.35 theorems), wire ladder, & `NF-01..NF-10` |
| [`formal/NthNestWire20.lean`](formal/NthNestWire20.lean) | Pure `Init`-only Lean 4.35.0 formalization: **`50` audited headline theorems (`162` public, `46` private)**, `0` errors/warnings/`sorry`/custom axioms |
| [`formal/PROOFS.md`](formal/PROOFS.md) | Theorem-by-theorem proof ledger & `#print axioms` audit (`formal_receipt.json`) |
| [`nth_nesting/REPORT_NTH_NESTING.md`](nth_nesting/REPORT_NTH_NESTING.md) | 3-seed CPU benchmark (`4×4` degree matrix, supervision controls, gate geometry, Henrici reg, `TGR-OMEGA-20`) |
| [`nth_nesting/`](nth_nesting/) | `stagecraft_nth.py`, `models_nth_nest.py`, `omega20_scheduler.py`, `diagnostics_nth.py`, `run_nth_nesting_bench.py`, `test_nth_nesting.py` (**`11/11` pytest PASS**), `receipts/` |
| [`wire20/REPORT_WIRE20.md`](wire20/REPORT_WIRE20.md) | 5-real-bank (`nb43`, `inky`, `basil`, `dory`, `huginn`) evaluation of `Wire-20 (20 B)` & `Wire-2.0 (72 B)` |
| [`wire20/`](wire20/) | `wire20_codec.py`, `wire20_eval.py`, `test_wire20.py` (**`11/11` pytest PASS**), `receipts/` |
| [`SHA256SUMS.txt`](SHA256SUMS.txt) | Canonical SHA-256 manifest of all deliverables |

## Reproduction Commands (Strictly CPU-Only, `0.0 MiB` GPU VRAM)

```bash
# 1. Kernel-verify Lean 4.35.0 formalization (0 errors, 0 warnings, 0 sorry, 0 custom axioms)
elan run leanprover/lean4:v4.35.0 lean -DwarningAsError=true research/nth_nest_wire20_01/formal/NthNestWire20.lean

# 2. Run all 22 pytest verification tests (11 wire20 + 11 nth_nesting)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 pytest -v research/nth_nest_wire20_01/wire20/test_wire20.py research/nth_nest_wire20_01/nth_nesting/test_nth_nesting.py

# 3. Re-run 3-seed N-th degree nesting & TGR-OMEGA-20 CPU benchmark (~7 min on 8 CPU workers)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -u research/nth_nest_wire20_01/nth_nesting/run_nth_nesting_bench.py --seeds 14001 14002 14003 --steps 520 --batch-size 96 --workers 8
```

## Governance Invariants
- **Compute & Hardware:** `0.0 MiB` GPU VRAM (`CUDA_VISIBLE_DEVICES=""`, `torch_cuda_initialized = false`), `\$0.00` paid compute.
- **Sealed Reserves:** `0` sealed reserve reads (`PROTECTED_SEALED_RESERVES_13` untouched; `Stagecraft` `sealed_confirm_reserved` `[1408001..1409999]` unopened; `CENTIPEDE` `confirm` explicitly labeled `EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT`).
- **EvalMath Gate:** All `12/12` unmodified `preflight.py --report --strict` runs (`7` `wire20` + `5` `nth_nesting`) exit `2` (`BLOCKED`, `confirmation_authorized = false`).
