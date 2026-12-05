"""Format independently paired visit results and retain the early-versus-late contrast."""
import csv
import json
import shutil

from run import sha, work

def section(out):
    expected = (17, 29, 41)
    completed = [visit for visit in expected if (work / f"native-visit{visit}-summary.json").is_file()]
    if not completed:
        return []
    lines = ["", "## Final-token query-write deletion", "",
        "The native CUDA hook subtracts the eight archived BPD component writes at the final prompt position at one visit per forward. "
        "The controls are a signed permutation of the displacement and a rank-eight SVD deletion rescaled to the BPD dose for each prompt. "
        "The packed-expert-offload CUDA runner uses its own dense reference. "
        "The identity lane had bitwise-equal logits to dense on all eight prompts at every completed visit.", "",
        "| Visit | BPD next-token changes | BPD minus dense | BPD minus direction sham | BPD minus dose-matched SVD | Worst post-cast dose mismatch |",
        "|---|---:|---:|---:|---:|---:|"]
    visit_rows = {}
    for visit in completed:
        summary_name = f"native-visit{visit}-summary.json"
        paired_name = f"native-visit{visit}-paired.jsonl"
        hook = json.loads((work / summary_name).read_bytes())
        assert sha(work / paired_name) == hook["paired_sha256"]
        records = [json.loads(line) for line in (work / paired_name).read_bytes().splitlines()]
        assert len(records) == 40 and all(row["visit"] == visit for row in records)
        visit_rows[visit] = {(row["root"], row["arm"]): row for row in records}
        shutil.copyfile(work / summary_name, out / summary_name)
        shutil.copyfile(work / paired_name, out / paired_name)
        bpd = hook["arms"]["bpd_zero"]
        controls = hook["bpd_minus_control_logprobs"]
        rotation = controls["rotated_sham"]["mean"]
        svd_control = controls["svd_dose_matched"]["mean"]
        mismatch = max(hook["maximum_relative_realized_mismatch"].values())
        lines.append(f"| {visit} | {bpd['top1_flips']}/8 | {bpd['mean_clean_reference_logprob_delta']:+.5f} | "
                     f"{rotation:+.5f} | {svd_control:+.5f} | {mismatch:.3%} |")
    if 17 in visit_rows and 41 in visit_rows:
        def difference(root, control, visit):
            arms = visit_rows[visit]
            return arms[root, "bpd_zero"]["clean_reference_logprob"] - arms[root, control]["clean_reference_logprob"]
        paired = []
        for root, arm in visit_rows[17]:
            if arm == "dense":
                assert visit_rows[17][root, arm]["token"] == visit_rows[41][root, arm]["token"]
                for control in ("dense", "rotated_sham", "svd_dose_matched"):
                    early = difference(root, control, 17)
                    late = difference(root, control, 41)
                    paired.append(dict(root=root, control=control, early=early, late=late, late_minus_early=late-early))
        (out / "native-early-late-paired.jsonl").write_text(
            "".join(json.dumps(row, allow_nan=False)+"\n" for row in paired), encoding="utf-8")
        def late_minus_early(control):
            values = [row["late_minus_early"] for row in paired if row["control"] == control]
            return sum(values)/len(values)
        lines.extend(["", f"From visit 17 to 41, the mean BPD contrast moved by {late_minus_early('dense'):+.5f} nats "
                          f"against dense, {late_minus_early('rotated_sham'):+.5f} against the direction sham, and "
                          f"{late_minus_early('svd_dose_matched'):+.5f} against dose-matched SVD. "
                          "[Per-prompt visit-41 minus visit-17 contrasts](native-early-late-paired.jsonl)"])
    for name in ("native-visit29.log", "native-visit29-device.csv"):
        source = work / name
        if source.exists():
            shutil.copyfile(source, out / name)
    device = work / "native-visit29-device.csv"
    if device.is_file():
        with device.open() as stream:
            used = [r.get("memory.used [MiB]", "") for r in csv.DictReader(stream, skipinitialspace=True)]
        peak = max(int(v.split()[0]) for v in used if v and v.split()[0].isdigit())
        lines.extend(["", f"The packed CUDA visit runs reached {peak:,} MiB of sampled physical GPU memory. "
                          "[Visit 29 outcomes](native-visit29-paired.jsonl) | [Visit 29 receipt](native-visit29-summary.json)"])
    missing = [str(visit) for visit in expected if visit not in completed]
    if missing:
        lines.extend(["", "Results are pending for visits " + ", ".join(missing) + "."])
    return lines
