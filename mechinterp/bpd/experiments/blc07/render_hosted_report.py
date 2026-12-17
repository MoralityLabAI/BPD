"""Render the published BLC-07 metrics and evidence limits from their receipts."""

import argparse
import json
from pathlib import Path

CORE = {
    "forward": "Forward traversal",
    "reverse": "Inverse traversal",
    "causal": "Causal edit",
    "nuisance": "Nuisance edit",
    "patch": "Boundary substitution",
    "meet_yes": "Compatible meet",
    "meet_no": "Incompatible meet",
}
METHODS = {
    "direct_answer": "Direct answer only",
    "direct": "Direct with scratchpad cue",
    "forward_cot": "Forward CoT",
    "backward_cot": "Backward CoT",
    "bidirectional": "Bidirectional",
    "prefix_supervision": "Prefix supervision",
    "intermediate_supervision": "Backward-derived intermediate state",
}


def load(directory, name):
    return json.loads((directory / name).read_bytes())


def ratio(row, key="exact"):
    return f"{row[key]}/{row['n']}"


def interval(data, precision=1, scale=1):
    if data is None:
        return "Unavailable"
    lo, hi = data["ci95"]
    return f"{scale * data['mean']:.{precision}f} [{scale * lo:.{precision}f}, {scale * hi:.{precision}f}]"


def real(x):
    return f"{x:.1f}" if x is not None else "—"


def depth_label(key):
    return {"2-3-4": "2–4", "5-6": "5–6"}.get(key, key)


def render(directory):
    main = load(directory, "main-report.json")
    extension = load(directory, "extension-report.json")
    manifest = load(directory, "datagoblin-manifest.json")
    preflight = load(directory, "behavioral-preflight.json")
    bands = {k: main["bands"][k] for k in ("2-3-4", "5-6")} | extension["bands"]
    print("# BLC-07 hosted Inkling development results\n")
    print(
        "BPD source `2ba574731231666630a6053fffea644c95ccef1f` includes PR #239. "
        "The CPU reference reproduced 5,376/5,376 exact outputs and all six original tests passed. "
        "The provider smoke returned the exact free-tier model ID. All inference ran through that ID.\n"
    )
    print(
        f"The main campaign completed {main['terminal']:,} terminal requests across "
        f"{main['complete_main_roots']} development roots and {main['train_roots']} train roots. "
        f"The extension completed {extension['terminal']:,} requests across "
        f"{extension['dev_roots']} new roots. Each generator seed contributes one graph per initial "
        "depth band or one graph per extension depth. The model checkpoint is shared across roots.\n"
    )
    deep = bands["5-6"]
    primary = deep["contrasts"]["bidirectional_vs_forward_cot"]
    hint = deep["contrasts"]["intermediate_supervision_vs_prefix_supervision"]
    saved = primary["observed_reasoning_tokens_saved"]["mean"]
    print(
        f"At depths 5–6, bidirectional prompting scored {ratio(deep['methods']['bidirectional'])} "
        f"and explicit forward CoT scored {ratio(deep['methods']['forward_cot'])}. "
        f"The paired mean reasoning-token saving was {saved:.1f} tokens. "
        "A negative saving indicates more observed tokens for the bidirectional prompt.\n"
    )
    print(
        f"The backward-derived state demonstration scored {ratio(deep['methods']['intermediate_supervision'])} "
        f"and the prefix demonstration scored {ratio(deep['methods']['prefix_supervision'])}. "
        f"{hint['jointly_exact_pairs']} pairs were correct under both prompts. "
        "The shared cap limits conclusions about successful traces under supervision.\n"
    )
    print("## Seven-arm exact accuracy\n")
    print("| Arm | " + " | ".join(map(depth_label, bands)) + " |")
    print("|---|" + "---:|" * len(bands))
    for arm, label in CORE.items():
        print(
            f"| {label} | "
            + " | ".join(ratio(b["methods"][arm]) for b in bands.values())
            + " |"
        )
    print(
        "\nEach cell scores the full JSON output. In the original traversal arms that includes the "
        "entire trace. Capped and malformed responses stay in the denominators. "
        "The conditional extension gate used forward endpoint accuracy against a 1/8 uniform-node "
        "baseline in both initial bands.\n"
    )
    print(
        "| Depth | Forward endpoint | Causal change | Nuisance unchanged | Nuisance both correct | Forward/inverse agree incorrectly | Incompatible false match |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for depth, band in bands.items():
        joint = band["pairs"]
        fields = [
            f"{joint[k]}/{joint['n']}"
            for k in (
                "causal_change",
                "nuisance_unchanged",
                "nuisance_both",
                "forward_reverse_agree_wrong",
                "incompatible_false_match",
            )
        ]
        print(
            f"| {depth_label(depth)} | {ratio(band['methods']['forward'], 'answer_exact')} | "
            + " | ".join(fields)
            + " |"
        )
    print(
        "\nPair denominators include unavailable sides. The machine-readable reports contain recovery, "
        "corruption, jointly correct causal edits, and per-arm usage, validity and latency.\n"
    )
    print("## Matched strategy prompts and in-context supervision\n")
    print(
        "| Depth | Method | Exact | Capped | Mean reasoning tokens observed | Median latency (s) |"
    )
    print("|---|---|---:|---:|---:|---:|")
    for depth, band in bands.items():
        for arm, label in METHODS.items():
            score = band["methods"].get(arm)
            if score:
                n_cap = score["length_capped"]
                print(
                    f"| {depth_label(depth)} | {label} | {ratio(score)} | {n_cap} "
                    f"| {real(score['reasoning_mean'])} | {real(score['latency_median'])} |"
                )
    print(
        "\n| Depth | Paired contrast | Accuracy change (pp), 95% interval | Reasoning tokens saved, 95% interval | Jointly exact pairs |"
    )
    print("|---|---|---:|---:|---:|")
    for depth, band in bands.items():
        for contrast, label in (
            ("bidirectional_vs_forward_cot", "Bidirectional over forward CoT"),
            (
                "intermediate_supervision_vs_prefix_supervision",
                "Intermediate state over prefix",
            ),
        ):
            score = band["contrasts"].get(contrast)
            if score:
                print(
                    f"| {depth_label(depth)} | {label} | {interval(score['accuracy_delta'], scale=100)} "
                    f"| {interval(score['observed_reasoning_tokens_saved'])} "
                    f"| {score['jointly_exact_pairs']} |"
                )
    print(
        "\nSeed-cluster bootstrap intervals are descriptive. Token counts measure the text returned in "
        "the provider's reasoning channel, retokenized with the Inkling-2 H200k tokenizer "
        "when the API omits a count. A shorter capped trace can coincide with failure. "
        "Latency measures terminal request time. Strategy prompts share their task information "
        "and output schema. The answer-only addendum ran after the original matched requests. Supervision shares the same verified example graph, midpoint and final "
        "label. That comparison varies the direction used to explain the example midpoint and "
        "measures in-context behavior without updating model weights.\n"
    )
    print("## Training handoff and preflight\n")
    print(
        f"DataGoblin independently replayed {manifest['verified_sft_rows']:,} train-only chat targets "
        f"across {manifest['training_roots']} train roots and {manifest['training_graph_hashes']:,} graph hashes. "
        f"{manifest['verified_model_rows']} targets use exactly verified Inkling structured outputs. "
        f"The remaining targets are solver-derived. The handoff contains {manifest['verified_repairs']} "
        "well-formed incorrect Inkling outputs paired with their verified solver corrections. "
        "Train and development graph hashes were disjoint. Natural-language deliberation remains "
        "in the raw receipts and is outside the verified supervision labels.\n"
    )
    print(
        f"Pinned EvalMath returned `{preflight['decision']}` in the behavioral sensitivity run. "
        "The nuisance input edit is a behavioral surrogate. The native strict invocation exited 1 "
        "because hosted inference supplied no physically dose-matched interventions or sham worlds. "
        "The study measures observable behavior and token use. Latent compaction remains unmeasured. "
        "Historical sealed cohorts were untouched.\n"
    )
    print(
        "Raw request and response bodies, failed attempts, cap probes, source hashes and replay instructions "
        "are indexed in [the evidence directory](hosted_results/README.md)."
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    render(args.directory)


if __name__ == "__main__":
    main()
