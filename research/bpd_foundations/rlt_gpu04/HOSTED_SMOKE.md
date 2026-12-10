# Hosted engineering receipt (initial implementation)

Source commit: `ee2de65fd058b6107c47889f2628b904aa3e1a6b`.
[Push workflow 48323997693](https://github.com/MoralityLabAI/BPD/actions/runs/48323997693),
job 148373957184. Python 3.12, CPU Torch 2.5.1, NumPy 2.3.5.
Verified from GitHub job logs: all three unit tests passed (0.911 s);
excluded smoke seed 1262499 completed all fourteen held arms, and the
independent NumPy audit reconciled 35,840 endpoints with maximum chord/radius
error 1.430511474609375e-6. All fourteen arms scored 0/128 on the four-word
joint primary, including adaptive and train-selected fixed. Gross adaptive
reset corruption was 0.0011160714285714285 (fraction of reset endpoints).
The smoke used eight teacher updates and five fit updates. This is an
engineering result on one excluded root, not the registered study and not
a basis for changing the recipe. No actual CUDA, development or confirmation
run was conducted in this preparation.

This subsequent audit-only amendment archives initial-state latent codes and
reconstructs predicted alpha from the recorded allocator coefficients. It
adds a same-host CPU replay check and uploads sanitized engineering receipt
JSON. Training, seeds, selection, arms, effects and resource thresholds
remain unchanged. See the latest workflow for results at the amended source.
