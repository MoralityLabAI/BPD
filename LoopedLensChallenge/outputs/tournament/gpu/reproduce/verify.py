"""Confirm the archived outputs cover all arms, visits and paired prompt identities."""
from collections import Counter
import hashlib
import json
import math

from run import overlays, sha, sprint

out = sprint / "outputs/tournament/gpu"
summary = json.loads((out / "summary.json").read_bytes())
rows = [json.loads(line) for line in (out / "paired.jsonl").read_bytes().splitlines()]
arms = ["dense", *overlays]
assert set(arms) == set(summary["arm_stats"])
assert Counter(row["arm"] for row in rows) == {arm: 8 for arm in arms}
ref = {r["root"]: r for r in rows if r["arm"] == "dense"}
assert len(ref) == 8 and len({row["input_ids_sha256"] for row in ref.values()}) == 8
assert summary["dense_repeat_parity"] == {
    "bitwise_payload_match_roots": 8,
    "maximum_absolute_clean_reference_logprob_delta": 0.0,
}
for row in rows:
    base = ref[row["root"]]
    for key in ("prompt", "input_ids", "input_ids_sha256", "clean_reference_token", "clean_baseline_logprob"):
        assert row[key] == base[key]
    assert row["clean_reference_token"] == base["token"]
    assert row["top1_flip"] == (row["token"] != base["token"])
    assert math.isclose(row["clean_reference_logprob_delta"],
                        row["clean_reference_logprob"]-base["top_token_logprob"], abs_tol=1e-9)
    assert set(row["query_mirror"]) == {"17", "29", "41"}
for arm in arms:
    receipt = summary["arm_stats"][arm]
    assert receipt["exit_code"] == 0
    assert receipt["overlay_tensors_loaded"] == int(overlays.get(arm) is not None)
    assert sha(out / f"{arm}.log") == receipt["log_sha256"]
    assert sha(out / f"{arm}-device.csv") == receipt["telemetry_sha256"]
assert set(summary["matched_sham_checks"]) == {"learned", "bpd-static", "calendar-32", "cl01-32"}

native_visits = (17, 29, 41)
for visit in native_visits:
    paired = out / f"native-visit{visit}-paired.jsonl"
    native = [json.loads(line) for line in paired.read_bytes().splitlines()]
    hook = json.loads((out / f"native-visit{visit}-summary.json").read_bytes())
    assert sha(paired) == hook["paired_sha256"]
    assert len(native) == 40 and len({(row["root"], row["arm"]) for row in native}) == 40
    assert all(row["visit"] == visit and row["input_ids_sha256"] == ref[row["root"]]["input_ids_sha256"] for row in native)
    for row in native:
        assert isinstance(row["token"], int) and math.isfinite(row["clean_reference_logprob"])
        assert row["clean_reference_logprob_delta"] == 0.0 or row["arm"] not in ("dense", "identity")
        if row["arm"] in ("bpd_zero", "rotated_sham", "svd_dose_matched"):
            assert row["dose"]["realized"] > 0.0
    assert hook["identity_logits_bitwise_equal"]
assert len((out / "native-early-late-paired.jsonl").read_bytes().splitlines()) == 24
print(f"Verified {len(rows)} SQUID outcomes and {len(native_visits)*40} packed-CUDA visit outcomes.")
