# BAE-04-INKY — Remote NDIF Bounded Autoencoders & BiBAE/Positron on Frozen Inkling-2-Mini

Contest-independent port of BAE-03 to Thinking Machines Lab's frozen 26B looped attention-residual MoE (`thinkingmachines/inkling-2-mini`) trained **100% remotely on NDIF** via `nnsight` `model.session(remote=True)` (zero local weight download, zero local GPU lease).

## Deliverables

- **Verdict Report:** [`VERDICT.md`](VERDICT.md)
- **Locked Preregistration:** [`PREREGISTRATION.json`](PREREGISTRATION.json)
- **NDIF & Backward Access Qualification:** [`ndif_qualify.py`](ndif_qualify.py), [`verify_splice_parity.py`](verify_splice_parity.py), [`receipts/ndif_qualification.json`](receipts/ndif_qualification.json)
- **Fresh Stagecraft Counterfactual Roots (`[980001..980102]`):** [`stagecraft_roots.py`](stagecraft_roots.py), [`receipts/bae04_stagecraft_manifest.json`](receipts/bae04_stagecraft_manifest.json)
- **Stage 1 (Prelude vs. Coda SAE @ `256/512 B`):** [`run_stage1_sae.py`](run_stage1_sae.py), [`receipts/bae04_stage1_prelude_coda_sae.json`](receipts/bae04_stage1_prelude_coda_sae.json)
- **Stage 2 (3-Pass Attention-Residual Dense BAE vs. Active-Only & Per-Pass SAE @ `256/512 B`):** [`harvest_3pass_adjoints.py`](harvest_3pass_adjoints.py), [`run_stage2_dense_bae.py`](run_stage2_dense_bae.py), [`receipts/bae04_stage2_dense_bae_attres.json`](receipts/bae04_stage2_dense_bae_attres.json)
- **Stage 3 (BiBAE / Positron Adjoint Supervision & Benign Counterfactual Top-`k` Swap):** [`run_stage3_bibae_positron.py`](run_stage3_bibae_positron.py), [`receipts/bae04_stage3_bibae_positron.json`](receipts/bae04_stage3_bibae_positron.json)
- **Offline Verification & Unit Tests:** [`verify_receipts.py`](verify_receipts.py), [`test_bae04_inky.py`](test_bae04_inky.py)

## Offline Verification

```bash
python mechinterp/bpd/experiments/bae04_inky/verify_receipts.py
python -m pytest mechinterp/bpd/experiments/bae04_inky/test_bae04_inky.py -v
```
