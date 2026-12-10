# FDN-06 CPU handoff for Dory

Status: prepared, prospective; no smoke or development model fit executed.
Local Python compilation and 3/3 geometry/label unit tests passed on the
previously checked native source bridge. Full-checkout smoke and all model
outcomes are untested. Hosted CI is unverified. The protocol and source are
frozen together before Dory's readout.

From the BPD repository root with CPU PyTorch and NumPy:

```sh
python -m unittest research.bpd_foundations.fdn06.test_transport -v
python -m research.bpd_foundations.fdn06.transport --smoke --out runs/fdn06-smoke
python -m research.bpd_foundations.fdn06.transport --out runs/fdn06
python -m research.bpd_foundations.fdn06.transport --out runs/fdn06-replay
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot runs/fdn06/pilot.json --report --strict --out runs/fdn06/preflight-report.json
```

Use the actual local EvalMath path (Windows or WSL). Save the strict exit code
even when nonzero. Compare roots and raw_sha256 between run and replay
(exclude wall_seconds); disclose any discrepancies instead of demanding
bit identity across different hosts. The runner creates a fresh output folder,
records full 11-way future logits, chosen donor indices, doses, directions'
ridge coefficients, exact labels, root metrics, weight and raw hashes, and
the planner input. Read PROTOCOL.md before opening outcomes. Report the main
donor-minus-scalar contrast and the common-chord localization separately.

No scientific claim is made until execution. Local source bridge is not a
full-checkout integration check. Source Git blob 0559dec9cd1dc81060cdc760c72cc4913c8a938f;
test blob 1ad7c255bc33e6123b1e7a3fb5b471dd89ade7e3. Parent FDN-05 results:
https://github.com/MoralityLabAI/BPD/tree/1df45db965357b0d07492b049951dffb761e86cb/research/bpd_foundations/fdn05
