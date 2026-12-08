# Retrospective native-state audit of FDN-07 primary arms

Fix this plan before running the replay. The historical development outcome
is already known, so this is an audit, not a new prospective experiment.
Use only the 12 registered development roots 1261201--1261212 and the saved
`mean6` and `maximin6` policies and logits from their SHA-locked raw artifacts.
Do not fit policies, create or access confirmation data, select roots or test
additional arms. The prior independent NumPy audit covered all recorded arms
and scores but did not regenerate native states.

For each root independently reconstruct the original 128-step CPU teacher,
verify its exact recorded weight digest and symbol mapping, regenerate the
length-three states, and use the saved policies. Reimplement the 90-degree
null-space H and full-space L rotations for those policies independently of
the original FDN-07 `edit` function. Run the same pinned native model forward
for all 20 continuation words. Compare resulting logits and predictions with
the original saved values, and recompute head parity, H/L radius and physical
chord errors against the original 1e-4 constraint. Recompute all-six scores
for each primary arm and paired gains/losses from these regenerated outputs.
Report every root, maximum absolute logit discrepancy, prediction mismatches,
physical errors, software/source hashes, inputs and failure details. If a
teacher hash, input hash, schema, tolerance, or prediction comparison fails,
retain the failure and do not describe it as a completed verification.

This is a same-host replay using the pinned native model and continuation
implementation, with an independently written edit and certificate check. It
does not independently validate the original training code, generate new roots,
calibrate the sham tail, establish cross-host reproducibility, or change the
original +10 pp development gate. Run as one externally supervised CPU job,
one PyTorch thread, under the existing 4 GiB process-tree cap, >=2 GiB free
host memory, 82 C stop and absolute overnight deadline. Preserve partial
results if a resource stop interrupts the audit.
