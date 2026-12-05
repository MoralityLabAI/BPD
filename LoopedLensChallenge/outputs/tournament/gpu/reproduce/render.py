"""Render the local diagnostic receipts into the tournament evidence folder."""
import json

from run import sprint

out = sprint / "outputs/tournament/gpu"
summary = json.loads((out / "summary.json").read_bytes())
stats = summary["arm_stats"]
rows = [json.loads(row) for row in (out / "paired.jsonl").read_bytes().splitlines()]

labels = dict([
    ("dense", "Dense checkpoint"),
    ("dense-repeat", "Dense repeat"),
    ("learned", "Frozen site-17 learned replacement"),
    ("svd", "Frozen rank-eight SVD"),
    ("sham", "Learned direction sham"),
    ("bpd-static", "Single-step native BPD factor export"),
    ("bpd-static-sham", "Single-step BPD direction sham"),
    ("calendar-32", "Calendar step-32 BPD factor export"),
    ("calendar-32-sham", "Calendar direction sham"),
    ("cl01-32", "CL01 seed-151 step-32 BPD factor export"),
    ("cl01-32-sham", "CL01 direction sham"),
])
lines = [
    "# Native Inkling site-17 development replay", "",
    "Each SQUID arm ran one greedy decoding step on the same eight public development prompt IDs. "
    "The outcome is the log probability assigned to the dense checkpoint's chosen token, alongside the edited next token. "
    "The prompts supply no externally graded endpoint. Each prompt contributes one paired observation.", "",
    "| SQUID arm | Top-token changes | Mean dense-reference logprob change | Sampled peak GPU MiB |",
    "|---|---:|---:|---:|",
]
for arm, label in labels.items():
    if arm in stats:
        s = stats[arm]
        lines.append(f"| {label} | {s['top1_flips']}/8 | {s['mean_clean_reference_logprob_delta']:+.5f} | {s['peak_gpu_MiB']:,} |")
unfinished = [label for arm, label in labels.items() if arm not in stats]
if unfinished:
    lines.extend(["", "Runs remaining at the time of this update include " + ", ".join(unfinished) + "."])
if all(k in stats for k in ("learned", "svd")):
    mean = stats["learned"]["mean_clean_reference_logprob_delta"] - stats["svd"]["mean_clean_reference_logprob_delta"]
    flips = {
        arm: {row["root"] for row in rows if row["arm"] == arm and row["top1_flip"]}
        for arm in ("learned", "svd")
    }
    shared = ", ".join(sorted(flips["learned"] & flips["svd"]))
    paired = {(row["arm"], row["root"]): row["clean_reference_logprob"] for row in rows}
    roots = [row["root"] for row in rows if row["arm"] == "dense"]
    higher = sum(paired["learned", root] > paired["svd", root] for root in roots)
    reading = f"The frozen learned replacement averaged {mean:+.5f} nats against rank-eight SVD on the dense-token outcome ({higher}/8 higher)."
    if flips["learned"] == flips["svd"] and shared:
        reading += f" Both arms changed the top token on the same prompt ({shared})."
    if "learned" in summary["matched_sham_checks"]:
        paired = summary["matched_sham_checks"]["learned"]["mean_paired_logprob_edit_minus_sham"]
        reading += f" The mean learned-minus-sham logprob was {paired:+.5f} nats."
        flipped_tokens = {
            arm: {row["root"]: row["token"] for row in rows if row["arm"] == arm and row["top1_flip"]}
            for arm in ("learned", "svd", "sham")
        }
        if flipped_tokens["learned"] == flipped_tokens["svd"] == flipped_tokens["sham"] and shared:
            reading += " The sham also produced the same replacement token on that prompt."
    visit_dose = "mean_clean_clamped_query_delta_l2"
    if visit_dose in stats["learned"] and visit_dose in stats["svd"]:
        ranked = stats["svd"][visit_dose]
        learned = stats["learned"][visit_dose]
        if all(learned[k] < ranked[k] for k in learned):
            reading += " The learned arm also had a smaller mean clamped query dose at each visit."
    lines.extend(["", reading])
parity = summary["dense_repeat_parity"]
if parity:
    lines.extend(["", f"The dense repeat matched {parity['bitwise_payload_match_roots']}/8 capture payloads bit for bit. "
                    f"The largest change in the dense token's logprob was {parity['maximum_absolute_clean_reference_logprob_delta']:.3g} nats."])
lines.extend(["", "## Interventions and controls", "",
    "SQUID loaded the frozen physical layer-17 query replacement once per edited run and applied it at all three visits "
    "(17, 29 and 41). The pretrained checkpoint and binary were held fixed. NVFP4 weights and routed experts ran on "
    "the RTX 5080 Laptop GPU with FP8 KV and the embeddings pinned in host RAM. MTP was disabled. "
    "The first learned run's memory samples cover the latter part of model loading and inference.", "",
    "The historical site-17 learned arm and SVD replace a query projection with a rank-eight factorization. "
    "The other three factor exports directly materialize the archived rank-eight VU term as a static replacement. "
    "The original closed-loop and readout trials used experiment-specific residuals, gates and normalization. "
    "The static weights sit 0.46% from the SVD operator for the single-step native fit, 1.51% for calendar step 32, "
    "and 1.37% for CL01 seed 151 step 32, measured by relative Frobenius distance.", "",
    "Each direction sham applies a signed permutation to the paired change from the dense query operator. "
    "This preserves the change's rank and output norm in exact arithmetic. "
    "The host RAM mirror uses FP32 arithmetic on BF16 weights and identical FP16 native dense inputs "
    "to measure encoding effects on dose across the 24 prompt-visits.", "",
])
if summary["matched_sham_checks"]:
    lines.extend(["| Paired direction control | Largest relative dose mismatch | Mean edited-minus-sham logprob | Roots with higher edited logprob |",
                  "|---|---:|---:|---:|"])
for arm, result in summary["matched_sham_checks"].items():
    lines.append(f"| {labels[arm]} | {result['maximum_relative_query_dose_mismatch']:.3%} | "
                 f"{result['mean_paired_logprob_edit_minus_sham']:+.5f} | {result['roots_higher_than_sham']}/8 |")
from render_visits import section
lines.extend(section(out))
lines.extend(["", "The raw SQUID records include each prompt, token IDs, vocabulary reference outcome, and per-visit mirror measurements. "
              "The receipt records source, executable, overlay and trace hashes. "
              "[Paired outcomes](paired.jsonl) | [Run receipt](summary.json) | [Replay sources](reproduce/README.md)"])
(out / "README.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
