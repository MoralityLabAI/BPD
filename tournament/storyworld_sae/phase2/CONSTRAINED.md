# TRN-06: train through the transported span

TRN-05 established learned map use, with weak BPD-specific benefit.
Here the residual correction is restricted to rank four:

    d = B_t G_theta(h_t, z_t, z_t C_t, t)
    h' = h_t + 2 ||h_t|| d / (1 + ||d||).

B_t is a frozen orthonormal basis of the measured response span at the
actual visit, with Procrustes orientation against the first visit.
The shared trainable MLP receives normalized raw h, map coordinates,
descriptor, and visit one-hot. Its signed coefficients write through B_t.
The original native norm/unembedding remains frozen. Every read uses only
one current activation; no donor, oracle, other visit, ID or answer options
are runtime inputs. This correction radius is a lens parameter, not a native
intervention dose.

Compare ten fixed-span maps (including equal-supervision random-source,
descriptor removal/shuffle, random residuals). Strengthen the clean
supervised control to a label cross-moment span. The SAE arm keeps actual
selected sparse features as coordinates and uses the corresponding decoder
span for output. Add dense plain, dense joint BPD and dense joint random
source controls, with active parameter count matched by hidden width before
training. The width difference is a disclosed architecture confound.
No unused parameter padding.

Replace saturated probability effects with native centered action logits.
Store actual logits alongside original full probabilities and verify parity.
Center within the fixed global monitor roster. All arms receive identical
signed finite-response rows and measured logit targets. The auxiliary loss
predicts the paired effect of h and h+r; no invented edited oracle labels.
Identical CE targets, batch schedule, optimizer and aux weight .05.

## Fixture

Reuse the exact TRN05 checkpoint from Actions run 47527967420, artifact
15935689026. Teacher SHA256:
07ad765cba0d016b7144ab5551b30d651832ff155cf88e95ba808e6a80dcb633.
All earlier development roots are exposed. New map roots [3000,3024),
lens-training roots [3100,3132), seen evaluation [3300,3324),
withheld-renaming-graph evaluation [3400,3424), and independently measured
causal evaluation [3500,3512). One frozen structured teacher and one
chain grammar; the teacher knew all graph renamings. No native Inky result.
Fixed 13 arms, 8 and 32 incremental label roots, two paired seeds,
240 AdamW updates, batch 32, rank 4, source dose .05 and correction cap 2.
Shared 24 labeled map roots are an additional cost. Freeze maps and
all fits before collecting evaluation. Report full-vocabulary intermediate
top-one accuracy, NLL, per-visit outcomes, actual radius, off-span
leakage and held-out centered-logit effect relative squared error
(zero predictor = 1). Native suffix is a structured model reference,
not competition coda.

Primary comparison: low incremental budget on withheld graph, joint BPD
vs equally supervised joint random-source; +5 pp meaningful floor.
12 comparison choices registered. Root is the independent within-checkpoint
unit; visits, seeds and variants are repeated measurements. Run pinned
EvalMath planner with measured development effect and random-map
exploratory sham difference. No confirmation cohort authorized or opened.
The 24 contexts cannot calibrate a 95/95 sham envelope.

Run from tournament/storyworld_sae with repository root in PYTHONPATH:
    python -m unittest phase2.test_constrained_lens -v
    python -m phase2.constrained_fixture --teacher path/to/teacher.pt --out runs/trn06

For native use, keep the existing loop_lens_native clean-bank, identity and
full-head parity contracts. Add actual full logits to raw transport traces,
then use centered_effect_bank, map_specs, fit_routed with native token IDs,
and streamed readout evaluation. The numerical API is provided; binding it
to an actual owner model remains a separate adapter task. No external
weight download, competition submission or phase-rule qualification.

## Results

[CONSTRAINED_RESULTS.md](CONSTRAINED_RESULTS.md) records the completed negative rank-four pilot and independent replay. No scientific confirmation admission.
