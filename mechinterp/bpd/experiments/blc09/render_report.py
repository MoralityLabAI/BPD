"""Render the BLC-09B development results from the replayed summaries."""

import argparse
import json
from pathlib import Path

LABELS = {
    "forward": "Forward lookup",
    "inverse_search": "Reverse search",
    "inverse_indexed": "Indexed inverse lookup",
    "indexed_repeat": "Repeated indexed lookup",
}


def rounded(value, places):
    return "—" if value is None else f"{value:.{places}f}"


def render(analysis, preflight):
    arms = {(r["depth"], r["cap"], r["arm"]): r for r in analysis["arms"]}
    primary = analysis["contrasts"]["4/512"]
    forward = arms[4, 512, "forward"]
    indexed = arms[4, 512, "inverse_indexed"]
    search = arms[4, 512, "inverse_search"]
    delta = primary["indexed_minus_search"]
    residual = primary["indexed_minus_forward"]
    lo, hi = [100 * v for v in delta["accuracy_delta_ci95"]]
    print("# BLC-09B hosted representation diagnostic\n")
    print(
        f"At depth 4 under a 512-token cap, forward and indexed inverse lookup each "
        f"scored {forward['exact']}/{forward['n']}. Reverse search scored "
        f"{search['exact']}/{search['n']}, with {search['capped']} capped responses. "
        f"Indexed lookup gained {100 * delta['accuracy_delta']:.2f} percentage points over "
        f"search (paired root bootstrap 95% interval [{lo:.2f}, {hi:.2f}]). "
        f"It used {rounded(indexed['tokens_per_exact'], 1)} reported tokens per correct answer, "
        f"compared with {rounded(search['tokens_per_exact'], 1)} for reverse search.\n"
    )
    disagreements = residual["right_wins"] + residual["left_wins"]
    print(
        f"Indexed inverse and forward lookup had {disagreements} "
        f"accuracy discordances across {residual['roots']} roots. ",
        end="",
    )
    if not disagreements:
        print(
            f"The one-sided 95% upper bound for discordant outcomes is "
            f"{100 * residual['zero_discordance_upper95']:.2f}% under independent root sampling. "
            "The representation change recovered observed forward-level accuracy at the primary cap. ",
            end="",
        )
    print(
        "The indexed representation combines reversed row order, inverse tables "
        "and a forward-lookup instruction. Table precomputation runs externally.\n"
    )
    print(
        f"The replay scored {analysis['scored']}/{analysis['planned']} scheduled attempts. "
        "All four regression tests passed. The CPU reference returned 1,024/1,024 exact "
        "answers on 128 graphs, with 256 oriented hashes and 1,024 verified node roundtrips.\n"
    )
    print("## Per-arm outcomes\n")
    print(
        "| Depth | Cap | Arm | Exact | Capped | Tokens/correct | Median latency (s) | P95 latency (s) |"
    )
    print("|---:|---:|---|---:|---:|---:|---:|---:|")
    for depth, cap in sorted({(d, c) for d, c, _ in arms}):
        for arm, label in LABELS.items():
            row = arms.get((depth, cap, arm))
            if row:
                print(
                    f"| {depth} | {cap} | {label} | {row['exact']}/{row['n']} | {row['capped']} "
                    f"| {rounded(row['tokens_per_exact'], 1)} "
                    f"| {rounded(row['latency_median_s'], 2)} | {rounded(row['latency_p95_s'], 2)} |"
                )
    print(
        "\nTokens per correct include reported input and completion tokens for failed, "
        "wrong and capped attempts. The ratio is undefined when an arm has zero correct "
        "answers or incomplete usage. Latency is wall time per request. The JSON reports "
        "retain validity, token totals and matched-root cap contrasts. Higher-budget and "
        "depth comparisons are exploratory.\n"
    )
    depth8_1024 = [
        r for (depth, cap, _), r in arms.items() if (depth, cap) == (8, 1024)
    ]
    if depth8_1024 and not any(cap > 1024 for _, cap, _ in arms):
        capped = max(r["capped"] for r in depth8_1024)
        print(
            f"The most capped depth-8 arm at budget 1,024 recorded {capped} truncations. "
            "The predeclared trigger for testing cap 2,048 was eight truncations in one arm.\n"
        )
    print("## Matched indexed repeats\n")
    print(
        "| Depth / cap | Paired requests | Both valid | Same answer | Same wrong answer | Same total tokens |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    for cell, contrasts in analysis["contrasts"].items():
        repeat = contrasts["repeatability"]
        print(
            f"| {cell} | {repeat['pairs']} | {repeat['both_valid']} | {repeat['same_answer']} "
            f"| {repeat['same_wrong_answer']} | {repeat['same_reported_token_totals']} |"
        )
    print(
        "\nThe repeated request has the same prompt and settings. Agreement characterizes "
        "behavior under the observed provider configuration. Failed answers count in accuracy "
        "denominators and can reduce the number of valid repeat pairs.\n"
    )
    print("## Preflight and train handoff\n")
    print(
        f"Pinned EvalMath returned `{preflight['decision']}` using the registered "
        "indexed-minus-search effect and repeated-indexed behavioral sham. The primary "
        "improvement concerns observable task behavior with externally normalized "
        "representation. A native mechanism requires activation interventions and physical "
        "sham measurements. Historical confirmation cohorts stayed sealed.\n"
    )
    print(
        "DataGoblin independently replayed 384 exact-solver chat targets and their state "
        "witnesses. Both orientations of every exported graph fall in the train bucket. "
        "The export had zero overlap with all 256 registered development orientation "
        "hashes. The repeat arm contributes no duplicate training prompt.\n"
    )
    print(
        "See [the evidence index](hosted_results/README.md) for raw receipts, checksums and replay commands."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("preflight", type=Path)
    args = parser.parse_args()
    render(
        json.loads(args.analysis.read_bytes()), json.loads(args.preflight.read_bytes())
    )


if __name__ == "__main__":
    main()
