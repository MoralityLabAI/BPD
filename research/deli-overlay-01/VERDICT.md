# DELI-OVERLAY-01 — Candid Verdict

**Verdict:** **`PHASE0_QUALIFIED_HOLD`** (Do **not** scale stock unmodified `Qwen3.5-0.8B` Q0-vs-Q2 semantic-localization claims on Q4 NPU without addressing the two empirical blockers uncovered in Phase 0.)

## Summary of Empirical Findings

1. **Same-weights provenance & zero-drift instrumentation PASS:** Fresh conversion of `Qwen/Qwen3.5-0.8B@2fc06364` (BF16 SHA-256 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`) matched all 7 Q4/Q8/scalar/config/tokenizer files bit-for-bit (`weights_q4_1.bin` `0164ba16...`), and `InstrumentedQwen35GimmeRunner` achieved `0.00e+00` read-only drift on both Q0 (24v) and Q2 (44v).
2. **Task competence gate FAIL on stock unmodified 0.8B:**
   - **Q0 (BF16):** Stagecraft `56.25%` (`1/8` roots flipped on constraint flip), Sudoku intermediate step `50.00%` (`0/8` flipped), Sudoku 9×9 grid `0.00%`.
   - **Q2 (BF16, exact same weights):** Collapses to **100% constant-`False` predictions** on both Stagecraft (`16/16`) and Sudoku step (`16/16`), and `0.00%` on 9×9 Sudoku grids (margin degrades `-1.625 -> -1.969`).
3. **BF16/Q4 quantization parity gate FAIL for decision invariance:** Q4_1 quantization (`margin_mae = 0.788` Q0, `0.402` Q2) flipped **75% (`3/4`) of candidate & top-1 decisions on Q0** and **25% (`1/4`) on Q2**. Quantization is demonstrably **not invisible** on narrow-margin tasks.
4. **Identical-scale physical-block overlay finding (positive mechanistic diagnostic):** Repeating `A4/B4/M4` on stock weights causes Cycle-2 residual norm inflation (`~1.5–2.0×` Q0 scale) and strong GatedDeltaNet linear-attention rotation (`cos ~0.15–0.20`), whereas full-attention stage exits (`phys 7, 11, 15`) retain high cross-visit alignment (`cos ~0.70–0.82`) and `C8` re-converges (`cos 0.891`).
5. **Anti-Goodhart #481 SAE/BAE & live causal validation FAIL to show semantic localization:** No readout-blind codec (`Plain`, `PCA`, `SAE`, `BAE`) exceeded chance or `CTRL_Shuffled_Visit_BAE`, and genuine live in-model BF16 ablation of the top plain-localized core site (`phys 15 mixer_out`) produced **less** shift than dose-matched shams in Q0 (`0.031` vs `0.313` ortho / `1.719` block) and sham-indistinguishable shift in Q2 (`0.125` vs `0.094`, `p = 1.0`).
6. **Resource & NPU Yield Compliance PASS:** `0 MiB` discrete GPU VRAM, `>= 8.2 GB` RAM free, `sealed_reads = 0`, and `0` competing NPU dispatches (yielded continuously to external active NPU worker `PID 8260`).
