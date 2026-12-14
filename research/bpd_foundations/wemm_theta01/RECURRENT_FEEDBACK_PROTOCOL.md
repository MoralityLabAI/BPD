# Theta feedback on the LRM-REV-02 revision models

Use all four archived, separately initialized and trained LRM-REV-02 GRU checkpoints from LoopedTransformers at `7cc0c62c9db0c98f901457ce26954da00569aa8a` (receipt publication commit `f932520ef9d88ef0fd5b3334e37a3fcd97bddd6e`). Every model failed the original late-stage competence threshold. The new intervention tests whether repeated Theta proposals can improve that endpoint on the same exposed development sources. Keep the pretrained Theta and all GRU parameters except `gru.weight_hh_l0` frozen. There is no confirmation cohort in this experiment.

## Feedback and applied dose

Each model receives three updates. At the start of each round, encode the *current* recurrent weight using native Qwen LAPE and the frozen Theta-200M posterior mean. Decode centered finite differences along eight shared seeded orthonormal latent directions at epsilon 0.02. QR yields the eight-dimensional physical weight subspace. Use the current task gradient projected into this subspace to choose the physical update. Each arm applies exactly 1% of the original tensor Frobenius norm per round, with relative delivery tolerance 0.00002 measured after FP32 writeback. Record net movement from the source weight separately. There are no accept/reject trials, early stopping based on outcomes, or learning-rate search.

Use the first 256 registered training indices per root for feedback, with corrected-position reminders and the published three-term Brier objective (weights 0.25, 0.25, 0.50). Final and roundwise readout uses all 512 archived development episode IDs per root, regenerated from the frozen source, and shares no episode IDs with feedback. The readout never enters proposal generation. The primary endpoint is equal-root mean stage-six Brier improvement of aligned WeMM decoder-only minus native Qwen. Record the full post-reminder probability vector, task loss, initial loss, stage 0 through 6 curve, recovery and corruption relative to the frozen model's top-posterior-class choice, hidden radius and realized radius changes on the same episodes. Keep the original full posterior target and stage-six competence cap 0.02. Check full native logits and hidden-state parity before updates.

## Arms

- Frozen checkpoint.
- Native Qwen encoder and decoder with fresh feedback.
- Native Qwen encoder and aligned WeMM decoder with fresh feedback.
- Native Qwen encoder and same-shape wrong-key aligned WeMM decoder with fresh feedback.
- Native Qwen encoder and aligned WeMM decoder with the initial feedback gradient replayed at each round. Theta still sees the current weight in each round.
- Two seeded rank-eight isotropic weight subspace shams with fresh feedback and the same dose.
- Unrestricted physical task gradient with the same feedback and dose.

The sham contrast is rank-eight seed B loss minus seed A loss. Secondary contrasts are descriptive. The registered minimum effect is 0.01 absolute unhalved Brier. Four independent model roots with an exposed readout cannot meet the scientific resolution or calibration gate. The preflight input and strict result are recorded for the same endpoint and controls. Its 59-world planning input is hypothetical and supplies no reserved or approved confirmation cohort. A practical threshold exceedance cannot release protected data.

Use the existing 16-row fit-only ridge bridge from NAN-THETA-01 without tuning and retain its fit indices, pins and hashes. The two new metadata prompts are the exact recurrent weight key and a same-shape readout key, under the same native LAPE instruction. Text conditioning is processed once with WeMM and Qwen, separately from the recurrent evaluation. No model or checkpoint files are copied to the published bundle.
