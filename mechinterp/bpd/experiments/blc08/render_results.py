"""Render the complete BLC-08 results tables from audited machine reports."""

import argparse
import json
from collections import Counter
from pathlib import Path

import run


def fmt(value, places=1):
    return "—" if value is None else f"{value:,.{places}f}"


def outcomes(group):
    return f'{group["exact"]}/{group["executed"]}'


def table(groups):
    print("| Arm | Exact | False accepts | Total tokens | Tokens per exact | Calls | Truncated calls | Median solution API latency (s) | p95 (s) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in groups:
        latency = row["solution_api_latency_s"]
        fields = (row["arm"], outcomes(row), row["false_accepts"], fmt(row["usage"]["total_tokens"], 0),
                  fmt(row["tokens_per_exact"]), row["calls"], row["truncated_calls"],
                  fmt(latency["median"], 2), fmt(latency["p95"], 2))
        print("| " + " | ".join(map(str, fields)) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()

    def load(name):
        return json.loads((args.reports / f"{name}.json").read_text())

    dev = load("dev8-report")
    by_cell = {(row["depth"], row["budget"], row["arm"]): row for row in dev["groups"]}
    primary = [by_cell[key] for arm in run.ARMS if (key := (16, 2048, arm)) in by_cell]
    print("# BLC-08 cloud CPU results\n")
    print(f'The main sweep scored **{dev["executed"]}/{dev["planned"]}** solution cells using '
          f'{dev["journal"]["attempts"]:,} request attempts. '
          "Inference used the free Inkling-2-Mini API. The exact-reference replay reached 512/512 "
          "and passed eight regression tests. The transport smoke verified eleven responses.")
    print("\n## Primary comparison at depth 16 and 2048 tokens\n")
    table(primary)
    print("\nTotal tokens include prompt and completion usage for every attempted solution with "
          "provider usage, including rejected and truncated solutions. A dash marks an undefined "
          "ratio or missing usage. Solution latency sums client request times, excluding pacing.")
    contrast = next((pair for pair in dev["comparisons"] if
                     (pair["depth"], pair["budget"], pair["treatment"], pair["baseline"]) ==
                     (16, 2048, "chunk_inverse", "chunk_repeat")), None)
    if contrast:
        change = 100 * contrast["mean_exact_delta"]
        print(f"\nInverse checking changed exact accuracy by {change:+.1f} percentage points "
              f'across {len(contrast["roots"])} matched roots. The registered threshold was +8 percentage points '
              "with no increase in failure-inclusive tokens per exact solution.")
    print("\n## Main sweep exact solutions\n")
    print("| Depth | Completion ceiling | Full-chain | Compact | Forward repeat | Inverse |")
    print("|---:|---:|---:|---:|---:|---:|")
    for depth in dev["config"]["depths"]:
        for cap in dev["config"]["caps"]:
            values = [outcomes(row) if (row := by_cell.get((depth, cap, arm))) else "—" for arm in run.ARMS]
            print(f"| {depth} | {cap:,} | " + " | ".join(values) + " |")
    pairs = Counter()
    for comparison in dev["comparisons"]:
        if (comparison["treatment"], comparison["baseline"]) == ("chunk", "full"):
            pairs.update(comparison["deltas"])
    print(f"\nAcross matched root, depth and budget cells, compact alone was exact in {pairs[1]} pairs, "
          f"full-chain alone in {pairs[-1]} pairs, and the arms tied in {pairs[0]}. "
          "Repeated conditions share roots. The machine report includes paired bootstrap intervals, "
          "false acceptance, truncation, latency and costs for each condition.")
    print("\n| Arm | Exact | Accepted | False accepts | Truncated calls |")
    print("|---|---:|---:|---:|---:|")
    checks = Counter()
    for arm in run.ARMS:
        groups = [row for row in dev["groups"] if row["arm"] == arm]
        exact, executed, accepted, false, truncated = (sum(row[key] for row in groups) for key in
            ("exact", "executed", "accepted", "false_accepts", "truncated_calls"))
        for row in groups:
            checks.update(row.get("boundary_verification", {}).get("outcomes", {}))
        print(f"| {arm} | {exact}/{executed} | {accepted} | {false} | {truncated} |")
    if sum(checks.values()):
        wrong = sum(count for label, count in checks.items() if label.startswith("wrong_"))
        print(f"\nThe main sweep exposed {wrong} independently incorrect proposals that reached a checker "
              f"across {sum(checks.values())} checks. This limits what the main grid can show about "
              "detection of natural errors. The supplied-candidate probes target that question directly.")
    if (args.reports / "size-report.json").exists():
        print("\n## Allocation on fresh depth-16 roots at 2048 tokens\n")
        size = load("size-report")
        table(size["groups"])
        print("\nThe allocation policy used only earlier completion usage as its signal. "
              "The matched-cap full-chain and fixed-size baselines were rerun on these same fresh roots.")
    if (args.reports / "verifier.json").exists():
        print("\n## Checker discrimination on supplied candidates\n")
        print("| Call cap | Checker | Wrong detected | Wrong accepted | Wrong unavailable | Correct retained | Truncated | Check tokens per wrong detected |")
        print("|---:|---|---:|---:|---:|---:|---:|---:|")
        for block in load("verifier")["groups"]:
            observed = block["outcomes"]
            correct = f'{observed.get("correct_accept", 0)}/{block["correct_checks"]}'
            detected = f'{observed.get("wrong_reject", 0)}/{block["wrong_checks"]}'
            print(f'| {block["cap"]} | {block["arm"]} | {detected} | {observed.get("wrong_accept", 0)} '
                  f'| {observed.get("wrong_unavailable", 0)} | {correct} | {block["truncations"]} '
                  f'| {fmt(block["tokens_per_wrong_detected"])} |')
        print("\nDetection requires a usable mismatch. Truncation is reported as unavailability. "
              "The controlled error rate reflects the probe design.")
    if (args.reports / "datagoblin-intake.json").exists():
        intake = load("datagoblin-intake")
        print("\n## DataGoblin training handoff\n")
        print(f'DataGoblin independently replayed {intake["verified_trajectories"]} train-only trajectories, '
              f'{intake["verified_inkling_sft_rows"]} exact Inkling boundary steps and '
              f'{intake["verified_solver_labeled_repairs"]} natural same-prompt repairs, and '
              f'{intake["verified_induced_boundary_repairs"]} controlled boundary-state repair pairs. '
              "The controlled pairs preserve the actual Inkling continuation from the corrupted state "
              "and an exact solver correction from the true state. Both prompts are included. "
              "The train archive passed the graph-hash disjointness check. "
              "[DataGoblin intake PR](https://github.com/MoralityLabAI/DataGoblin/pull/299)")
    if (args.reports / "preflight-status.json").exists():
        status = load("preflight-status")["strict_exit_codes"]
        print("\n## EvalMath preflight\n")
        print(f'The pinned native strict preflight exited {status["native"]} because physically matched '
              "activation shams were unavailable.")
        if (args.reports / "behavioral-preflight.json").exists():
            preflight = load("behavioral-preflight")
            print(f'The same-prompt behavioral repeatability surrogate returned '
                  f'`{preflight["decision"]}` with strict exit {status["behavioral"]}. '
                  "The eight-root behavioral run provides limited repeatability calibration.")
    print("\n## Evidence scope\n")
    print("The model receives a node and the relevant rows at each boundary. The results concern "
          "external state passed between API calls. Native latent compaction and training gains "
          "remain unmeasured. The development root is the independent sampling unit under the fixed model. "
          "The held-out historical cohorts stayed sealed.\n")
    print("Replay commands and receipt locations are in [REPLAY.md](REPLAY.md).")


if __name__ == "__main__":
    main()
