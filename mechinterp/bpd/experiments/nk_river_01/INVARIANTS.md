# NK-RIVER-01 INVARIANTS — surviving invariants across the four banks

Numbers from `receipts/nk_river_01_eval_receipt.json`, `receipts/synth_bos_law_receipt.json`,
`receipts/labels_receipt.json`; bank stats recomputed by `banks.py` loaders (unsealed splits only).

## Surviving invariants (present in every bank)

1. **Rotation-contraction discontinuities between consecutive visit-pairs exist in all four banks**
   (Procrustes rotation displacement `||R_{v+1}-R_v||_F/sqrt(k)` and max log-contraction-ratio change
   between consecutive visit-pairs, fitted on train-fit roots in per-visit standardized space):

   | bank | rot_disp range over steps | contr logratio max range |
   |---|---|---|
   | nb43 | 1.18 - 1.33 | 0.46 - 1.91 |
   | inky | 1.40 - 1.43 | 1.60 - 2.13 |
   | basil | 0.84 - 1.39 | 0.59 - 4.37 |
   | dory | 0.50 - 0.87 | 0.17 - 0.98 |

   The loop operator's rotation and contraction change discontinuously between visit-pairs in every
   bank, independently of token position and activation RMS (computed in standardized space,
   visit-pair-local). Basil shows the largest contraction discontinuity (4.37 log-ratio at step0->1,
   its dual diffusion clock boundary).

2. **Outcome concentrates at the loop boundary.** nb43 per-visit correct fraction
   [v0..v5] = [0.50, 0.50, 0.459, 0.53, 0.50, **0.804**]; inky [0.50, 0.50, 0.50, 0.504, 0.512,
   **0.73**]. Visits before the last sit at chance; the semantic outcome is decided at the final
   visit, while the clock (visit index, RMS) advances uniformly — the cartography must localize the
   causal transition at the boundary, not spread credit across visits.

3. **The clock baseline already decodes terminal outcomes at bank level** (coherence AUROC clock:
   nb43 0.771, inky 0.732, basil seen 0.688 / unseen 0.626, dory seen 0.581 / unseen 0.586). Any
   apparent-progress claim must beat this clock floor; families that do not (dory unseen coherence
   transport 0.367) are clock-contaminated or anti-signal.

4. **Clock-matched pairs are separable by causal families on centipede banks** (T1 win rate nb43
   bae_64b 0.929 / pca 0.857 at clock 0.500; inky bae 0.933 / pca 0.867 at clock 0.333) — same
   positions/visits, different outcomes are separable beyond the clock there.

5. **Equivalent outcomes at different positions are NOT position-separable by the purer families**
   (T2 distance-from-chance among correct plays, basil unseen pca 0.494 -> |d|=0.006; dory unseen
   pca 0.491 -> 0.009) while the clock baseline decodes perfectly (1.0 / 0.0 -> |d|=0.5).

## Negative findings (preserved verbatim in receipts)

* **Transport family clock contamination on basil unseen OOD**: T2 decode AUROC bae_64b 1.000 and
  transport 1.000 among correct plays (clock baseline 1.000) — on OOD unseen families the BAE and
  transport codes decode the token-position bucket perfectly; pca_visit 0.494 does not. The
  transport family also anti-separates dory unseen coherence (AUROC 0.367 < chance) and loses T1
  on nb43 (0.393) — transport-aware features are not uniformly causal.
* **BAE T2 contamination on basil unseen** (1.000) although BAE wins T1 on centipede banks.
* **Clock below chance in centipede T1** (inky clock 0.333, dory clock 0.395): within clock-matched
  pairs the clock baseline anti-ranks outcomes; matched-clock strata can invert naive clock probes
  (negative finding: clock features are not merely useless, they can actively mislead).
* **dory transport coherence below chance on seen (0.440) and unseen (0.367)**; dory bank coherence
  for all families near/below clock floor on unseen (pca 0.448).
* **Synthetic P2 premise not spontaneous**: untrained layer-1+MLP+LayerNorm BOS-projection CV across
  later tokens median 3.66-3.82 (SYNTH.md) — the law's constancy premise is emergent, not generic.
* **Intervention magnitude does not monotone with label valence in the nb43 shard** (tv_shift means:
  RESOLVE 0.193 > PRESERVE_VALID 0.109 > UNKNOWN 0.100 > REGRESS 0.026 > REINFORCE_WRONG 0.015);
  magnitude-matched label contrasts must not pool shards (inky margin_recovery range -10..10).

## Not invariant (does not survive)

* No single family wins clock-matched separability in all four banks (BAE wins centipede T1,
  transport wins basil/dory T1); no family is clock-pure in all banks (basil unseen T2 failures).
  Winner-free conclusion: family choice must be bank- and split-specific; report both T1 and T2.
