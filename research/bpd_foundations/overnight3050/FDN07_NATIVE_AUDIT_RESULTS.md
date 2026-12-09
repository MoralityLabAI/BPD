# Native-state replay of FDN-07 primary arms

The fixed [audit plan](FDN07_NATIVE_AUDIT_PLAN.md) was committed as
`0ee9f92` before replay. For each of the 12 historical development roots,
the audit retrained the original 128-step native teacher and matched its
recorded weight SHA-256 and symbol mapping. It then regenerated the
length-three states, reconstructed Mean6 and Maximin6 edits from the saved
policies using a separately written rotation, and ran the pinned native
continuation code for all 20 words.

All 61,440 primary-arm continuation endpoints had identical predictions to
the retained originals; the maximum absolute difference across their full
logit vectors was **0.0** in this environment. The maximum recomputed error
across head parity, H/L radii and H/L chords was **3.33786e-6**, below the
registered **1e-4** limit. Recomputed all-six counts were **1125/1536** for
Mean6 and **1217/1536** for Maximin6, with 104 paired gains and 12 losses.
These reproduce the historical +5.9896 percentage-point difference, which
remains below the +10-point advancement threshold.

The [per-root audit receipt](receipts/fdn07_native_audit/report.json)
records physical errors, logit differences, input hashes and native source
Git blobs. The historical local raw manifest's Git blob matches the one at
the pinned FDN-07 source commit; it binds the original receipt and each raw
NPZ. The CPU supervisor recorded 31.531 seconds including startup, maximum
sampled temperature 76 C, peak process-tree RSS 590,745,600 bytes and
minimum available RAM 13,974,499,328 bytes. PyTorch was 2.10.0+cu128, with
CUDA hidden; the original receipt used PyTorch 2.10.0+cpu.

This improves the physical audit for the two primary arms: the previous audit
checked the stored certificates without regenerating the edited native
states. Both replays use the same native model and continuation source, and
this audit reused the original trained policies. It did not independently
reimplement teacher training, refit policies, replay the other arms, add
independent roots, calibrate the sham tail or test another host. It therefore
does not change the development verdict or establish generalization.
