# User-authorized provisioning and bounded restart

On 2026-12-09 the user explicitly requested provisioning the missing Qwen
and Theta checkpoints and a compatible runtime, followed by resumption under
the same resource limits. This authorizes controlled downloads of those
specific public model files and installation of a compatible local runtime;
it supersedes the original prohibition on automatic provisioning only for
these named assets. It does not authorize other models, cloud compute,
protected data, a merge, or an implicit restart of the stopped Dory pilot.

The previous overnight window has elapsed. Treat this user-requested restart
as a new bounded session starting no later than 2026-12-09 10:44:06 Asia/Taipei,
with an absolute end at 18:44:06 and the final hour, from 17:44:06, reserved
for audit and handoff. All original 3 GiB VRAMorama admission, 2 GiB PyTorch
allocator, 2 GiB free host RAM, 82 C stop, one-major-model-at-a-time and
<=2 GiB generated-output limits remain in force. Use external resource and
absolute-time supervision for scientific runs. A true Dory rerun would need
a new prospective registration; the earlier pilot's no-restart rule remains.

Provision only the official Qwen/Qwen3-Embedding-0.6B revision
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` (Apache-2.0) and
weightspacelabs/theta-200M revision `0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5`
(MIT), including Theta's genuine LAPE store. Fetch explicit files into a
local input directory, verify their publisher Git or LFS hashes and exact
inventories, and retain local SHA-256 manifests. These downloaded source
inputs total about 3.82 GB and are separate from the <=2 GiB research-output
cap. Never commit model weights or credentials. Use local-only model loading
after provisioning and retain source revisions, license evidence and failures.

Preserve the original architecture-disjoint family-provenance requirements,
16-prompt parity and numeric gates, and all behavioral decision thresholds.
The missing genuine family/schema audit must be completed before interpreting
held-out LAPE scores. Existing development outcomes are not new evidence;
the historical +5.99 pp FDN-07 result remains below its +10 pp gate.
