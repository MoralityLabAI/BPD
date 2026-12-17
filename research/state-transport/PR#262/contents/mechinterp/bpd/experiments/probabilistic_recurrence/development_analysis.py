"""Root-level ITT analysis and strict EvalMath inputs for the registered development run."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import NormalDist, mean, median

from .development_run import REGISTRATION, payload, write_json

SIGNIFICANCE_CONTROLS = (
    "shuffled_credit", "entropy", "displacement", "diagonal", "covariance",
    "random_site", "sign_reversed", "shuffled_direction", "random_direction",
    "zero_edit", "extra_depth",
)


def bootstrap(values, picks):
    if not values:
        return None
    if picks is None:
        rng = random.Random(403712)
        picks = [[rng.randrange(len(values)) for _ in values] for _ in range(4096)]
    resampled = sorted(sum(values[i] for i in sample)/len(values) for sample in picks)
    return [resampled[102], resampled[3993]]


def paired(left, right, picks):
    diffs = [int(a) - int(b) for a,b in zip(left,right,strict=True)]
    gains, losses = diffs.count(1), diffs.count(-1)
    discordant = gains + losses
    p_value = min(1.0, 2 * sum(math.comb(discordant, k)
                              for k in range(min(gains, losses) + 1)) / 2**discordant)
    return {"credit_wins": gains, "credit_losses": losses,
            "ties": len(diffs)-discordant, "difference": mean(diffs),
            "bootstrap_95": bootstrap(diffs, picks), "mcnemar_p": p_value}


def auc(values):
    positives = [v for wrong,v in values if wrong]
    negatives = [v for wrong,v in values if not wrong]
    if not positives or not negatives:
        return None
    return sum((a > b) + 0.5*(a == b) for a in positives for b in negatives)/(len(positives)*len(negatives))


def adjudicate(envelope):
    output = payload(envelope)
    if output is None:
        return envelope["status"], None
    limit = 6 * 1024**3
    # A late supervisor observation can report exit code zero after the hard
    # deadline. Preserve that receipt and apply the registered ITT failure rule.
    if (envelope["arm_wall_seconds"] > 25
            or envelope["peak_process_commit_bytes"] > limit
            or envelope["working_set_flags"] & 4 == 0
            or envelope["job_commit_limit_bytes"] != limit
            or envelope["hard_working_set_limit_bytes"] != limit):
        return "resource_rejected", None
    return "completed", output


def stable_wrong_predictions(rows, sensitivities, wrong, threshold):
    records = []
    for (root, result, arms), sensitivity, is_wrong in zip(rows, sensitivities, wrong, strict=True):
        earlier, latest = result["baseline_predictions"][-2:]
        if not is_wrong or earlier != latest:
            continue
        later = arms.get("extra_depth")
        later_depth = later["depth"] if later is not None and later["depth"] > 3 else None
        records.append({
            "root_id": root["id"], "prediction": latest,
            "correct_cells": arms["fixed_depth"]["correct_cells"],
            "maximum_delayed_sensitivity": sensitivity,
            "low_sensitivity": sensitivity <= threshold,
            "sampled_later_depth": later_depth,
            "same_wrong_prediction_at_later_depth": (
                later["prediction"] == latest if later_depth is not None else None),
        })
    return records


def analyze(roster, receipts):
    reg = json.loads(REGISTRATION.read_text())
    roots = json.loads(roster.read_text())["roots"]
    if len(roots) != reg["root_count"]:
        raise ValueError("incomplete registered roster")
    rng = random.Random(822297)
    picks = [[rng.randrange(len(roots)) for _ in roots] for _ in range(4096)]
    results = {}
    receipt_hashes = {}
    secondary = []
    preflight_rows = []
    numerical_gate = True
    for rank in reg["ranks"]:
        rows = []
        statuses = Counter()
        timings = []
        peaks = []
        for i, root in enumerate(roots):
            envelopes = []
            for prefix in ("", "extra_"):
                path = receipts / f"{prefix}r{rank:02}_{i:03}.json"
                data = path.read_bytes()
                receipt_hashes[path.name] = hashlib.sha256(data).hexdigest()
                envelopes.append(json.loads(data))
            shared, extra = envelopes
            shared_status, model_out = adjudicate(shared)
            extra_status, extra_out = adjudicate(extra)
            if model_out is None and extra_out is not None:
                # The extra-depth time was set using a policy that failed admission.
                extra_status, extra_out = "unmatched_after_resource_rejection", None
            statuses["shared_" + shared_status] += 1
            statuses["extra_" + extra_status] += 1
            if shared.get("arm_wall_seconds") is not None:
                timings.append(shared["arm_wall_seconds"])
                peaks.append(shared["peak_process_commit_bytes"])
            if model_out is None:
                arms = {}
            else:
                if model_out["root_id"] != root["id"] or model_out["rank"] != rank:
                    raise ValueError(f"mismatched receipt at root {i}, rank {rank}")
                arms = dict(model_out["arms"])
                for name, arm in arms.items():
                    target = 0 if name in ("zero_edit", "fixed_depth") else 2
                    if not arm["exact_replay"] or abs(arm["delivered_state_norm"]-target) > 1e-4:
                        raise ValueError(f"edit failed certification at {i}, rank {rank}, {name}")
            if extra_out is not None:
                if extra_out["exact_replay"] is not True:
                    raise ValueError("extra-depth certification mismatch")
                arms["extra_depth"] = extra_out
            if set(arms) != set(reg["arms"]):
                numerical_gate = False
            rows.append((root, model_out, arms))
        binary = {name: [bool(arms.get(name, {}).get("exact", False)) for _,_,arms in rows]
                  for name in reg["arms"]}
        contrasts = {name: paired(binary["credit"], binary[name], picks) for name in SIGNIFICANCE_CONTROLS}
        for name, measure in contrasts.items():
            if rank != 4 or name != "shuffled_credit":
                secondary.append(measure)
        arm_metrics = {}
        for name, exact in binary.items():
            available = [arms[name] for _,_,arms in rows if name in arms]
            arm_metrics[name] = {"assigned":len(roots), "certified":len(available),
                                 "exact_boards":sum(exact), "exact_rate":mean(exact),
                                 "exact_bootstrap_95":bootstrap(exact,picks)}
            for field in ("observed_change","predicted_change","correct_cells","recovered_cells","corrupted_cells"):
                vals = [arm[field] for arm in available if field in arm]
                if vals:
                    arm_metrics[name]["measured_mean_" + field] = mean(vals)
                    arm_metrics[name]["measured_mean_" + field + "_bootstrap_95"] = bootstrap(vals,None)
        valid = [(root, r, arms) for root,r,arms in rows if r is not None]
        max_delayed = [max(v["delayed_local_sensitivity"] for v in r["sensitivity"].values())
                       for _,r,_ in valid]
        wrong = [not arms["fixed_depth"]["exact"] for _,_,arms in valid]
        site_summary = {}
        for site in ("1", "2"):
            for field in ("current_local_sensitivity", "delayed_local_sensitivity",
                          "forward_covariance_trace", "forward_covariance_current_score_variance",
                          "forward_covariance_terminal_score_variance"):
                observations = [result["sensitivity"][site][field] for _,result,_ in valid]
                if observations:
                    site_summary.setdefault(site, {})[field] = {
                        "mean":mean(observations), "bootstrap_95":bootstrap(observations,None)}
        threshold = median(max_delayed) if max_delayed else None
        wrong_stable = stable_wrong_predictions(valid, max_delayed, wrong, threshold)
        wrong_stable_low = [record for record in wrong_stable if record["low_sensitivity"]]
        rho = {}
        for method in ("credit", "entropy", "displacement", "diagonal", "covariance"):
            agreement = []
            for _, r, _ in valid:
                scores = r["selector_scores"][method]
                scans = r["site_interventions"]
                product = (scores["1"]-scores["2"]) * (scans["1"]["observed_change"]-scans["2"]["observed_change"])
                agreement.append((product > 0) - (product < 0))
            rho[method] = {"mean_signed_two_site_agreement": mean(agreement) if agreement else None,
                           "bootstrap_95": bootstrap(agreement,None)}
        results[str(rank)] = {
            "timing": {"shared_median_seconds": median(timings) if timings else None,
                       "shared_peak_seconds_including_teardown": max(timings) if timings else None,
                       "peak_process_commit_bytes": max(peaks) if peaks else None,
                       "mean_credit_seconds": mean(r["selection_seconds"]+arms["credit"]["continuation_seconds"] for _,r,arms in valid) if valid else None,
                       "mean_extra_budget_minus_actual": mean(d) if (d := [arms["extra_depth"]["budget_seconds"]-arms["extra_depth"]["seconds"] for _,_,arms in valid if "extra_depth" in arms]) else None,
                       "mean_extra_depth": mean(ds) if (ds := [arms["extra_depth"]["depth"] for _,_,arms in valid if "extra_depth" in arms]) else None},
            "rank":rank, "statuses":dict(statuses), "arms":arm_metrics,
            "paired_contrasts":contrasts, "localization":rho, "site_sensitivity":site_summary,
            "discarded_covariance_trace_mean":mean(r["discarded_covariance_trace"] for _,r,_ in valid) if valid else None,
            "observational_wrong_board_auc":auc(list(zip(wrong,max_delayed,strict=True))),
            "observational_wrong_board_entropy_auc":auc([(not arms["fixed_depth"]["exact"],r["baseline_blank_entropy"]) for _,r,arms in valid]),
            "wrong_stable_predictions":wrong_stable, "sensitivity_low_threshold_dev_median":threshold,
            "wrong_stable_low_sensitivity_count":len(wrong_stable_low),
            "wrong_stable_low_sensitivity_later_depth_checked_count":sum(
                r["sampled_later_depth"] is not None for r in wrong_stable_low),
            "wrong_stable_low_sensitivity_persisted_at_later_depth_count":sum(
                r["same_wrong_prediction_at_later_depth"] is True for r in wrong_stable_low),
            "derivatives_and_continuations": {k:sum(r["operations"][k] for _,r,_ in valid) for k in ("primal","jvp_directions","vjp","readout_grad")},
        }
        if rank == 4:
            for root, _, arms in valid:
                success = lambda name: int(arms[name]["exact"])
                preflight_rows.append({"unit_id":root["id"],
                    "paired_effect":str(success("credit")-success("shuffled_credit")),
                    "sham_effects":[str(success(name)-success("zero_edit"))
                                    for name in ("shuffled_credit","random_site","random_direction")]})
    if len(secondary) != 32:
        raise ValueError("registered multiplicity changed")
    adjusted = 0
    for index, m in enumerate(sorted(secondary,key=lambda m:m["mcnemar_p"])):
        adjusted = min(1,max(adjusted,m["mcnemar_p"]*(len(secondary)-index)))
        m["holm_p"] = adjusted
    primary = results["4"]["paired_contrasts"]["shuffled_credit"]
    discordance = (primary["credit_wins"]+primary["credit_losses"])/len(roots)
    z = NormalDist().inv_cdf(.975) + NormalDist().inv_cdf(.8)
    paired_planning = None if discordance == 0 else math.ceil((z*math.sqrt(discordance)/.05)**2)
    summary = {"schema":"PF-BPD-01/development-results/v1","root_count":len(roots),
               "primary":primary,"ranks":results,"all_arms_numerically_certified":numerical_gate,
               "paired_discordance":discordance,"paired_normal_80pct_units_for_5pp":paired_planning,
               "sham_calibration_roots":len(preflight_rows),"failed_primary_roots":len(roots)-len(preflight_rows),
               "raw_receipt_sha256":receipt_hashes}
    pilot = {"schema_version":1,"experiment_id":"PF-BPD-01-stage1-rank4",
             "independent_unit":"one independently generated unique-solution Sudoku puzzle under one frozen checkpoint",
             "alpha":"0.05","scientific_min_effect":"0.05","target_effect":"0.05",
             "measurement_resolution":"0.005","sham_quantile":"0.95","sham_confidence":"0.95",
             "planned_comparisons":1,"confirm_units_planned":1024,
             "pilot_from_development_only":True,"heldout_sealed":True,"units_independent":True,
             "pilot":preflight_rows}
    return summary,pilot


def archive_raw_receipts(directory, target, expected_hashes):
    """Store original receipt bytes losslessly as a deterministic gzip JSONL."""
    temporary = target.with_suffix(".tmp")
    with temporary.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as archive:
        for name, expected in sorted(expected_hashes.items()):
            data = (directory / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"receipt changed during analysis: {name}")
            envelope = {"filename": name, "sha256": expected, "json_utf8": data.decode("utf-8")}
            archive.write((json.dumps(envelope, ensure_ascii=True) + "\n").encode("utf-8"))
    temporary.replace(target)
    with target.open("rb") as raw:
        return hashlib.file_digest(raw, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roster","receipts","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    summary,pilot=analyze(args.roster,args.receipts)
    args.out.mkdir(parents=True,exist_ok=True)
    summary["raw_receipt_archive_sha256"] = archive_raw_receipts(
        args.receipts, args.out/"RAW_RECEIPTS.jsonl.gz", summary["raw_receipt_sha256"])
    write_json(args.out/"ANALYSIS.json",summary)
    write_json(args.out/"EVALMATH_INPUT.json",pilot)


if __name__ == "__main__":
    main()
