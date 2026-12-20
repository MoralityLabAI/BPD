"""Replay the causal accounting, rank forecast and probe statistics from receipts."""
import math
import numpy as np

from forecast import K, ROLES, measurements
from metrics import interval, outcomes, resample
from records import N, emit, read, sources

EPS = math.sqrt(math.log(2*55/.05)/(2*N))


def assess(data, fit, role):
    avg = data["accuracy"].mean(0)
    out = dict(accuracy=avg.tolist(), simultaneous=np.column_stack(
        (np.maximum(0, avg-EPS), np.minimum(1, avg+EPS))).tolist())
    if fit is None:
        assert not data["total"].any() and (avg == .5).all()
        return out
    den = data["total"].sum()
    observed = data["actual"].sum()
    total = data["total"].mean()
    e = data["projected"].sum(0)/den
    assert np.all(np.diff(e) >= -1e-7)
    b = resample(N, 76319)
    sigma = fit["sigma"]
    phi = np.vectorize(lambda z: .5*math.erfc(-z/math.sqrt(2.)))
    oracle = phi(np.sqrt(data["projected"])/(2*sigma))
    upper = phi(np.sqrt(data["total"])/(2*sigma))
    gap_bound = np.minimum(.5, np.sqrt(data["bound"])/(2*sigma*math.sqrt(2*math.pi)))
    assert (upper[:, None] - oracle <= gap_bound + 1.e-5).all()
    width = read("factors-"+role+"-test")["shape"][0]
    err = np.abs(e[8:]-fit["power"])
    linear = np.abs(e[8:]-fit["linear"])
    out.update(energy=e.tolist(), random_reference=(K/width).tolist(),
               energy_ci=interval((b@data["projected"])/(b@data["total"])[:, None]),
               residual=(data["residual"].sum(0)/den).tolist(),
               tail_bound=(data["bound"].sum(0)/den).tolist(),
               missing_score=(1-data["missing"].sum(0)/observed).tolist(),
               aware_score=(1-data["aware"].sum(0)/observed).tolist(),
               native_roundoff=data["roundoff"].sum().item()/den,
               increment_to_base=data["adapter"].sum().item()/den,
               rms=math.sqrt(total), gaussian=oracle.mean(0).tolist(),
               full_gaussian=upper.mean().item(), gap_bound=gap_bound.mean(0).tolist(),
               power_mae=err.mean().item(), linear_mae=linear.mean().item(),
               within_tolerance=int(sum(err<=.05)))
    return out


def model_results():
    forecast = read("forecast")
    assert set(forecast["fits"]) == {"receiver-1", "receiver-2", "sender-1", "sender-2", "sender-3"}
    tests = {}
    for role in ROLES:
        for name, data in measurements(role, "test"):
            tests[name] = assess(data, forecast["fits"][name], role)
    return tests


def summary():
    rx, tx = read("receiver-test"), read("sender-test")
    result = outcomes(rx["rows"], tx["signal"], tx["off"])
    result["threshold"] = 32*read("gate")["report"]["mechanistic_variation_floor"]
    result["mean_relative_dose"] = float(np.mean(tx["relative_dose"]))
    result["max_relative_dose"] = float(max(tx["relative_dose"]))
    result["changed_full_heads"] = sum(x > 0 for x in tx["max_changes"])
    result["max_dose_error"] = max(abs(a["delivered"]/a["requested"] - 1)
                                   for r in rx["rows"] for p in r["arms"] for a in p)
    result["max_radius_error"] = max(abs(a["radius_change"]) for r in rx["rows"]
                                     for p in r["arms"] for a in p)
    return result


def report():
    inputs = ["gate", "forecast", "factors-receiver-test", "factors-sender-test"]
    return dict(source=sources("results.py", "metrics.py", "forecast.py", "OBSERVABLES.md", "BOUNDS.md"),
                inputs={s: read(s)["receipt_sha256"] for s in inputs},
                causal=summary(), tracking=model_results(), hoeffding=EPS)


if __name__ == "__main__":
    result = report()
    emit("results", **result)
    print(result["causal"]["primary"])
    for key, values in result["tracking"].items():
        print(key, values.get("power_mae"), values["accuracy"][-1])
