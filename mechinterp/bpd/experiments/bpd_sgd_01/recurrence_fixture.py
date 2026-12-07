"""Exact synthetic cross-visit covariance controls on antithetic perturbations."""

import json

import numpy as np


def run():
    q = np.array([[1., .3], [.3, .6]])
    sqrt = np.linalg.cholesky(q)
    fixtures = {
        "cancellation": -np.eye(2),
        "expanding": np.array([[1.15, .1], [0., 1.05]]),
        "stable_nonnormal": np.array([[.8, .4], [0., .7]]),
    }
    out = {}
    for name, matrix in fixtures.items():
        visits = 12
        shared = np.eye(2) @ sqrt.T
        fresh = np.eye(2 * visits).reshape(2 * visits, visits, 2) @ sqrt.T
        s, f = np.zeros((2, 2)), np.zeros((2, 2))
        shared_states, fresh_states = np.zeros_like(shared), np.zeros((2 * visits, 2))
        rows = []
        for visit in range(visits):
            s = matrix @ s + np.eye(2)
            f = matrix @ f @ matrix.T + q
            shared_states = shared_states @ matrix.T + shared
            fresh_states = fresh_states @ matrix.T + fresh[:, visit]
            shared_cov = s @ q @ s.T
            rows.append({
                "visit": visit + 1, "shared_trace": float(shared_cov.trace()), "fresh_trace": float(f.trace()),
                "shared_max_abs": float(np.max(np.abs(shared_cov - shared_states.T @ shared_states))),
                "fresh_max_abs": float(np.max(np.abs(f - fresh_states.T @ fresh_states))),
            })
        out[name] = rows
    gates = {
        "all_covariances_match": max(max(r["shared_max_abs"], r["fresh_max_abs"])
                                     for rows in out.values() for r in rows) < 1e-10,
        "cancellation_shared_zero_fresh_positive": out["cancellation"][-1]["shared_trace"] == 0
        and out["cancellation"][-1]["fresh_trace"] > 0,
        "expanding_shared_trace_grows": out["expanding"][-1]["shared_trace"] > out["expanding"][0]["shared_trace"],
        "stable_nonnormal_cross_visit_terms": abs(out["stable_nonnormal"][-1]["shared_trace"]
                                                - out["stable_nonnormal"][-1]["fresh_trace"]) > 1,
    }
    return {"evidence": "SYNTHETIC_ONLY", "gates": gates, "fixtures": out}


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(int(not all(result["gates"].values())))
