# Paired one-block control for the depth-transfer probe

Register this additional control before reading any new-depth geometry or
teacher fidelity outcomes. For each of the same two smoke seeds and 12
development seeds in `TRM_DEPTH_TRANSFER_PLAN.md`, reconstruct the
two-block model's deterministic **initial** state and copy all shared
embedding, first-block, head and buffer values into a newly constructed
one-block teacher. Use the identical symbol map, teacher update count,
optimizer, loss, clipping, hidden width, cycle counts and gradient export
procedure. The second block exists only in the two-block teacher. Train the
one-block model separately and retain its final digest, loss, fidelity and
all 16 gradient chunks per root. Same-seed arms are a pair, not extra
independent roots.

Verify shared initialization exactly, run the two engineering smoke pairs,
reconstruct every final one-block teacher, and independently finite-difference
one fixed first-chunk direction per root. Preserve all failed roots; do not
substitute seeds or select on fidelity. Evaluate the same original fit-only
PCA, frozen Theta Jacobians and fixed random bases on both arms, without
changing rank or fitting on the new roots. Report all root-paired capture
differences, arm averages and fidelity, with no statistical claim or new
threshold. The comparison controls shared initial weights and symbols but
the separately optimized trajectories still differ, so the observed
gradient geometry does not identify a causal mechanism or a behavioral
effect. All pairs share the same unary algebra and remain exploratory
development evidence, not confirmation or a reopened Theta gate.

All execution remains CPU only with CUDA hidden, the 87 C or lower hardware
limit, the existing memory/output caps and the original session deadline.
