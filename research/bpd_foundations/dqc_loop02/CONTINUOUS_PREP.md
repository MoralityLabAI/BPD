# Continuous actuator preparation (DQC-LOOP-02)
 
Read PROTOCOL.md and AGENTS.md. Parent e5467f73c6e9a8f895e6f28442c5938b68f5a310. All original evidence gates remain unchanged. These additions are a prepared exposed-data instrument, not a new registered native result.
 
## Implementation
- continuous.py: FIT basis construction (global, token-local, random global, random token-local; 32 independent scalar coefficients in each 768-D Sudoku carry), orthogonality audit, differentiable exact-dose sphere, offline projected gradient search, FIT-only coefficient imitation and failure classifier metrics. Each cell has two continuous local coefficients in the local arm; all cells may be written simultaneously. This uses a greater write interface than the discrete 16-action selector; report coefficients and precision separately. Equal 18 forward / 16 backward evaluations per search case across continuous arms (two starts, eight updates). Exact dose 0.01 times pre-edit carry norm, relative delivery error <=1e-4. Exact verifier is used to choose between evaluated candidates offline; the continuous global optimum is not known. The searched success is a lower bound. A deployed policy can exceed it, so search-policy difference is not certified nonnegative regret. Search uses labels only offline and the fitted policy receives sensor coordinates only at decision time.
- run_continuous_exposed.py: six saved DQC-01 DEV checkpoints, same 4% disturbance, pass 2 -> 8, clean control, regenerated split custody, old baseline parity, seven observers and per-root outcome bits. CPU guarded. No new roots; all retrospective. Check locally that weights_only loading accepts trusted tensor checkpoint format; if not, regenerate or use the existing approved safe tensor format. No insecure deserialization or auto-download. Preserve failed receipts and do not relax parity. The full-carry arm is a learned controller, not an exact oracle.
- test_continuous.py: synthetic engineering assertions. Run from this folder: python test_continuous.py . All assertions and compilation of these three new Python modules passed locally with CPU Torch 2.10.0 (Python 3.13.5). Synthetic fixture recovered 8/8; no native checkpoints were scored in chat. The 75%-prevalence fixture shows how raw 75% accuracy can coincide with 50% balanced accuracy. See continuous_receipt.json.
 
## Replay on Neon
From the repo root, with the pinned Theta-02 worktree on PYTHONPATH:
 
```
python research/bpd_foundations/dqc_loop02/test_continuous.py
python -m research.bpd_foundations.dqc_loop02.audit_discrete --checkpoint-dir "<DQC-01 scratch>/dev_ckpts" --out "<scratch>/dqc02_discrete.json"
python -m research.bpd_foundations.dqc_loop02.run_continuous_exposed --checkpoint-dir "<DQC-01 scratch>/dev_ckpts" --out "<scratch>/dqc02_continuous.json"
```
 
Run discrete audit first. On the exposed roots, diagnose headroom, dose and policy transfer. For fresh development, amend and lock a distinct namespace, outer FIT/DEV separation, actuator selection, matched sham/fixed policies, exact quantized physical read/write budgets, all comparison counts and gates before training/scoring. The exposed runner alone lacks the fresh cohort driver and required prospective shams, so it cannot advance the scientific gate. Follow PROTOCOL.md for the 15 pp attainable FIT gate, 10 pp primary effect and EvalMath strict preflight. Preserve no-op and clean corruption, and no confirmation release. No native GPU spend required.
 
## Local preparation SHA-256
- continuous.py: 2ea561bf5758c6e6b435c5112ddf3243ed9f67af680eef73704543c657a53ddf
- test_continuous.py: 67bfe5dbe648a0b8c14846a75d34c353efd9accc5eff656bffbfef7eeff5004e
- run_continuous_exposed.py: 430fc66f136edd9e0626f95c2b193ec063fc663948e9c79eb88488ff3b0b04de
- continuous_receipt.json: 5cb2a37fee5ec06e0c4d5a8d91ff0320d9f7b0669fdeaf2944babaf94f171401
