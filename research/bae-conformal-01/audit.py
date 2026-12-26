"""Extract only published summaries, verify Git pins and recompute countable quantities."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "sources.json").read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_pins(repo):
    # Never contact a remote, fetch weights, import model code or enumerate cohorts.
    ids = [str(i) for i in range(32)]
    specs = [PINS[i]["url"].split("/blob/")[1].replace("/", ":", 1) for i in ids]
    p = subprocess.run(["git", "-C", str(repo), "--no-lazy-fetch", "cat-file", "--batch"],
                       input=("\n".join(specs) + "\n").encode(), capture_output=True, check=True)
    data = p.stdout
    receipts = {}
    for i in ids:
        line, _, data = data.partition(b"\n")
        fields = line.decode().split()
        require(len(fields) == 3 and fields[:2] == [PINS[i]["blob"], "blob"],
                f"missing or incorrect pin {i}: {line!r}")
        size = int(fields[2])
        raw, data = data[:size], data[size+1:]
        require(hashlib.sha256(raw).hexdigest() == PINS[i]["sha256"], f"digest {i}")
        if PINS[i]["url"].endswith(".json"):
            receipts[int(i)] = json.loads(raw)
    return receipts


def only(d, keys):
    return {k: d[k] for k in keys.split()}


def extract(r):
    b, q, lock, ink = r[10], r[5], r[23], r[28]
    require(q["locked_prereg_sha256"] == PINS["23"]["sha256"], "lock hash")
    require(not q["sealed_reserves_opened"] and not q["basil_confirm_cohort_reopened"], "custody")
    data = dict(basil={}, qwen={}, inky={}, qwen_3ab={}, inky_swap={}, inky_single={},
                basil_n=only(b["sealed_split_manifest"], "n_items n_roots"),
                qwen_header=only(q, "n_independent_roots n_plays locked_prereg_sha256"),
                inky_n=ink["stagecraft_manifest"]["splits"],
                inky_geometry=ink["stage2_3pass_geometry"], qwen_geometry=r[3]["arms"],
                basil_geometry=only(r[1]["geometry_and_variance"],
                                    "stage_stats core_coupling diffusion_vs_visit_variance n_samples"),
                wire=ink["wire_byte_audit"], horizon=r[20]["horizons"],
                inky_single_tests=r[31]["paired_root_tv_tests"],
                qwen_preflight=r[21]["evalmath_preflight_runs"])
    for budget, t in b["budgets"].items():
        rows = {}
        for name, a in t["arms"].items():
            if name.startswith("core_") and "rnd" not in name:
                s = a["storage"]
                dist = a["behavioral_distortion"]
                rows[name] = dict(tv=dist["tv_mean"],
                                  oracle=dist["oracle_preservation"]["recon_oracle_accuracy"],
                                  inc=a["representation_fidelity"]["recurrent_increment_nmse"],
                                  **only(s, "code_bytes_per_unit details encode_flops_per_unit param_count"))
        data["basil"][budget] = dict(rows=rows, paired=t["verdict"][
            "pairwise_core_bae_vs_baselines"]["core_sae_per_visit"])
    for arm, a in q["arms"].items():
        for src in [a, r[4]["arms"][arm]]:
            require(src["weights_sha256_before"] == src["weights_sha256_after"]
                    and src["base_weight_updates"] == 0, "base changed")
        require(a["probe_visits"] == lock["role_matched_probe_visits"][arm], "probes")
        for budget, t in a["budgets"].items():
            require(t["locked_hybrid_kt_ks"] == lock["arms"][arm][budget]["selected_hybrid_kt_ks"],
                    "allocation drift")
            data["qwen"][arm + "/" + budget] = dict(
                **only(a, "n_confirm_roots probe_visits clean_forced_av_acc"),
                **only(t, "locked_hybrid_kt_ks mam02_frontier_tv_inc_flop"),
                scores={m: only(v, "bytes_max tv_mean inc_nmse enc_mflops params")
                        for m, v in t["scores"].items()},
                paired=t["paired_contrasts_vs_hybrid"]["hybrid_minus_bae_dense_tv"])
        live = r[4]["arms"][arm]
        swap = live["swap_patch_test_3b"]
        data["qwen_3ab"][arm] = dict(
            directions=swap["n_valid_directions"],
            abs_logit={k: {m: v["mean_abs_delta_logit"] for m, v in site.items()}
                       for k, site in live["splice_test_3a"].items()},
            flip8={m: v["k=8"]["flip_to_cf_rate"] for m, v in swap["methods"].items()})
    for budget, t in ink["budgets"].items():
        rows = {}
        for key, a in t["arms"].items():
            if key.startswith(("ctrl_", "ablation_")):
                continue
            require(abs(statistics.mean(a["root_tv"]) - a["tv_mean"]) < 1e-5, "root TV")
            rows[key] = only(a, "code_bytes k_dense_eff tv_mean nmse_attres_mean resource_cost")
        data["inky"][budget] = dict(rows=rows, gate=t["verdict_label"],
                                    paired=t["paired_root_tv_tests"][
                                        "bae_dense_attres_vs_sae_per_pass_attres"])
    for name, a in r[31]["sites"].items():
        data["inky_single"][name] = {
            b: dict(pca_eff=t["pca"]["extra"]["k_dense_pca_eff"],
                    pca=t["pca"]["tv_mean"], sae=t["sae_topk"]["tv_mean"],
                    kurt=a["eval_geometry"]["kurt_ctrD"])
            for b, t in a["budgets"].items()}
    for name, a in r[29]["eval_3B_counterfactual_swap"].items():
        v = a["k8"] if "k8" in a else a["full"]
        data["inky_swap"][name] = dict(recovery=statistics.mean(v["root_recovery"]),
                                       flip=v["verdict_flip_rate"],
                                       splice=r[29]["eval_3C_live_recon_splice"].get(name, {}).get("tv_mean"))
    return data


def dominates(a, b):
    return all(x <= y for x, y in zip(a, b, strict=True)) and a != b


def frontier(scores):
    return sorted(k for k, row in scores.items() if not any(
        dominates(other, row) for other in scores.values()))


def geometry(rows, stack, raw, ctr):
    ranks = [v["effective_rank"] for v in rows]
    return dict(erank=ranks, stack=stack, ratio=sum(ranks)/stack,
                raw=[v[raw] for v in rows], centered=[v.get(ctr) for v in rows])


def compute(data):
    geo, basil, qwen, inky = {}, {}, {}, {}
    b = data["basil_geometry"]
    c = b["core_coupling"]
    geo["basil"] = geometry([b["stage_stats"][f"core_v{i}"] for i in range(4)],
                            c["stacked_4visit_erank_raw"], "excess_kurtosis_mean", None)
    v = b["diffusion_vs_visit_variance"]
    geo["basil"].update(balanced_ratio=sum(geo["basil"]["erank"])/c["stacked_4visit_erank_balanced"],
                        content_corrected=16*v["frac_total_content"],
                        content_complement=1-v["frac_total_dynamics"],
                        visit_main_upper=v["frac_total_recurrent_visit"] + .000005)
    for name, a in data["qwen_geometry"].items():
        geo[name] = geometry(a["visits"], a["stacked_4visit_effective_rank"],
                             "excess_kurtosis_raw_across_D", "excess_kurtosis_centered_across_D")
        geo[name].update(visit=a["visit_main_effect_var_frac"],
                         residual=1-a["visit_main_effect_var_frac"])
    ig = data["inky_geometry"]
    for name, prefix in [("b1_layers_6_11", "b1"), ("b2_layers_12_17", "b2_active"),
                         ("attres_b1_b2", "attres_b1_b2")]:
        geo[name] = geometry([p[name] for p in ig["per_pass_train"].values()],
                             ig["stacked_3pass_train"][prefix+"_3pass"]["effective_rank"],
                             "kurt_rawD", "kurt_ctrD")
    for bname, t in data["basil"].items():
        f = {}
        bits = {}
        for name, a in t["rows"].items():
            d = a["details"]
            if "k_per_visit" in d:
                n = 4*d["k_per_visit"]*(d["idx_bytes"] + d["val_bytes"])
            else:
                n = 2*(d["code_dim"] if "code_dim" in d else d["code_dim_total"])
            require(n == a["code_bytes_per_unit"], "Basil layout")
            bits[name] = n*8
            f[name] = (a["tv"], a["inc"], a["encode_flops_per_unit"])
        basil[bname] = dict(bits=bits, point_front=frontier(f), paired=t["paired"])
    for name, t in data["qwen"].items():
        kt, ks = t["locked_hybrid_kt_ks"]
        n = 2*kt + 4*ks
        require(n == (256 if "256" in name else 512) and
                all(a["bytes_max"] == n for a in t["scores"].values()), "Qwen layout")
        f = {m: (v["tv_mean"], v["inc_nmse"], v["enc_mflops"])
             for m, v in t["scores"].items() if not m.startswith("ctrl_")}
        front = frontier(f)
        require(front == sorted(t["mam02_frontier_tv_inc_flop"]["point_global_frontier"]),
                "rounded score frontier differs from source")
        d, h, s = (f[m] for m in ("bae_dense", "hybrid_sct_bae", "sae_per_visit"))
        qwen[name] = dict(bits=8*n, point_front=front, dominated=sorted(set(f)-set(front)),
                          dense=d, hybrid=h, sae=s, tv_ratio_sae_dense=s[0]/d[0],
                          dense_dominates_hybrid=dominates(d, h),
                          paired_holm=t["paired"]["holm_p"],
                          minimum_tv=min(f, key=lambda m: f[m][0]))
    for bname, t in data["inky"].items():
        w = data["wire"][bname]
        require(sum(w["k_sparse_per_pass"])*4 == sum(w["k_dense_per_pass"])*2 == int(bname),
                "Inkling layout")
        bits = {m: 16*v["k_dense_eff"] if v["k_dense_eff"] else 8*int(bname)
                for m, v in t["rows"].items()}
        inky[bname] = dict(active_bits=bits, capacity_bits=int(bname)*8,
                            pair_dense_encoder_mac2=2*13824*bits["bae_dense_attres"]//16,
                            pred_b1_extra_decoder_mac2=2*6912*bits["bae_dense_active_only_pred_b1"]//16,
                            stage1_pca_bits={k: v[bname]["pca_eff"]*16
                                             for k, v in data["inky_single"].items()})
    return dict(geometry=geo, basil=basil, qwen=qwen, inky=inky)


def save_or_check(name, obj, write):
    path = HERE / name
    if write:
        path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n",
                        encoding="utf8", newline="\n")
    else:
        require(json.loads(path.read_text()) == json.loads(json.dumps(obj)), name + " drift")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, help="BPD checkout with pinned blobs locally available")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.repo:
        data = extract(read_pins(args.repo))
        save_or_check("evidence.json", data, args.write)
    else:
        data = json.loads((HERE / "evidence.json").read_text())
    result = compute(data)
    save_or_check("audit.json", result, args.write)
    print("Verified", len(result["qwen"]), "Qwen cells. Dense dominates standard hybrid:",
          sum(a["dense_dominates_hybrid"] for a in result["qwen"].values()))
