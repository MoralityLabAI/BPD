# Continuation after the 87 C restart

This continuation used the remaining time in the existing bounded local
session; the final hour remains reserved for audit and GitHub handoff. It
did not restart the stopped Dory pilot, access protected cohorts or run a
causal Theta or joint pilot.

* The frozen small-Qwen translator was tested on two additional previously
  screened architecture classes. Equal-family ridge cosine was 0.895758
  versus 0.837072 for the strongest control. Exact target rows and scores
  were independently replayed. These are additional development classes,
  not confirmation or held-out Theta pretraining data.
* An exploratory layer-index diagnostic found same-role retrieval increased
  from 0.338542 exact top-1 to 0.489583 when another layer with the same
  normalized role and shape was accepted. Fixed wrapper and numeric-name
  perturbations produced small average translated-score changes against the
  original stored targets, without measuring the 8B model on new prompts.
* A two-block native teacher gradient export completed, but its registered
  directional audit failed for one root. A post-failure local check also
  failed; the source explicitly casts normalization to FP32. Those
  two-block development gradients were retained but not scored.
* Twelve fresh one-block model/symbol roots passed the prospectively fixed
  derivative audit. The unchanged original fit-only PCA captured 0.457274
  of gradient energy, versus 0.029041 for random and 0.022469 for translated
  Theta. This is observational geometry on the same unary algebra.
* At the fixed lens base, translated and shuffled-key Theta sampled
  subspaces overlapped by 0.982563, while translated Theta's overlap with
  fit-only PCA was 0.025708. A mixed-device parity limitation remains.
* The supplied target-bit column of the 4-by-5 R weight accounted for about
  96.6% and 96.9% of R-gradient energy in the two one-block root sets. Its
  fixed rank-4 coordinate basis matched the fit-only R-PCA4 capture closely.
  The four latent input coordinates had mean RMS about 0.07 versus target
  magnitude one. These are descriptions, not behavioral effects.
* A fixed eightfold latent-input counterfactual changed the fresh-cohort
  target-column R-gradient share from 0.968754 to 0.456116, while changing
  the full gradient norm. The original cohort failed its fixed derivative
  check and was not scored. Upstream derivatives and the max-loss branch
  also changed; these associations do not isolate a causal repair mechanism.

Every result has a prospective plan, source-bound receipts and numerical
replay. The original four-family alignment and failed Theta advancement
criteria are unchanged. See the linked result files, `RESEARCH_ROADMAP.md`,
and the final continuation audit for remaining decisions.
