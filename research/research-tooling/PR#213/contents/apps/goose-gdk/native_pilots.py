"""Native BPD intervention and equal-presentation selection pilots, CPU only.

No pretrained model, external data, or sealed split. A physical linear matrix
is reused four times. Native BPD wraps a copy of the target; all clean weight
residuals are retained. Zero ablations and clean-input RMS rotations are
descriptive pilot controls, not proof of matched realized intervention dose.
"""
from __future__ import annotations
import copy
import dataclasses
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from torch import nn
from torch.nn import functional as F
from mechinterp.bpd.components import BPDModel, RolloutTrajectory
from mechinterp.bpd.config import AblationConfig
from mechinterp.bpd.analysis import (
    classify_transient_sustaining, compute_transition_operator,
)
from mechinterp.bpd.nulls import sample_per_pass_rms_matched_rotations

T = 4
C = 3
H = 8
ROTATIONS = 4
ATOL = 2e-6
ROOTS = (173, 271, 389, 503)
ARMS = ("uniform", "loss", "bpd_net", "shuffled_bpd")
MODULE = "shared"


class TinyLoop(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(4, H)
        self.shared = nn.Linear(H, H)
        self.head = nn.Linear(H, 2)

    def forward(self, x, trace=False):
        h = x.new_full((len(x), H), 0.1)
        states, logits = {}, {}
        for t in range(T):
            h = torch.tanh(self.input(x[:, t]) + self.shared(h))
            states[t] = h.unsqueeze(1)
            logits[t] = self.head(h).unsqueeze(1)
        return (states, logits) if trace else logits[T - 1][:, 0]


def data(seed, n):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, T, 4, generator=g)
    # Delayed XOR: first and last observations jointly determine the answer.
    y = ((x[:, 0, 0] > 0) ^ (x[:, -1, 1] > 0)).long()
    return x, y


def new_model(seed):
    torch.manual_seed(seed)
    return TinyLoop()


def wrap(native):
    return BPDModel(copy.deepcopy(native), {MODULE: C}, max_passes=T,
                    init_svd=True,
                    ablation=AblationConfig(mode="zero", sphere_rescale=False))


@torch.no_grad()
def capture(model, x):
    with model.target_capture():
        states, logits = model.target_model(x, trace=True)
        inputs = model.collect_recorded_inputs(expected_passes=T)
    return RolloutTrajectory(readouts=logits, boundary_states=states,
                             module_inputs=inputs)


def delta(a, b):
    return max(float((a[k] - b[k]).abs().max()) for k in a)


@torch.no_grad()
def parity(native, model, x):
    states, logits = native(x, trace=True)
    clean = capture(model, x)
    error = max(delta(states, clean.boundary_states), delta(logits, clean.readouts))
    if error > ATOL:
        raise ValueError("native clean parity failed")
    return clean, error


@torch.no_grad()
def intervention():
    model = new_model(71).eval()
    x, _ = data(72, 32)
    bpd = wrap(model)
    clean, error = parity(model, bpd, x)

    def rollout():
        return capture(bpd, x)

    roles = classify_transient_sustaining(bpd, clean, rollout, n_rotations=ROTATIONS,
                                         seed=73, min_effect=1e-2)
    transition = compute_transition_operator(bpd, clean, rollout)
    restored = rollout()
    restore = max(delta(clean.boundary_states, restored.boundary_states),
                  delta(clean.readouts, restored.readouts))
    if restore > ATOL or bpd.wrappers[MODULE].intervention is not None:
        raise ValueError("intervention leaked into clean replay")
    assert transition.matrix.shape == (C, C)
    assert transition.per_pass_matrices.shape == (T - 1, C, C)
    assert len(roles) == C
    assert torch.isfinite(transition.matrix).all()
    w = bpd.wrappers[MODULE]
    return {"schema": "bpd.goose.intervention.v1",
            "scope": "untrained_seeded_tinyloop_cpu_fixture",
            "passes": T, "components": C, "constructed_model_roots": 1,
            "training_updates": 0, "task_outcomes_scored": 0,
            "factor_init": "SVD with full residual retained on clean target",
            "ablation": "zero; sphere_rescale=false",
            "rotation_control": "per-pass RMS on clean inputs; four descriptive draws",
            "rotations_per_component": ROTATIONS,
            "parity": {"clean_max_abs": error, "restore_max_abs": restore,
                       "tolerance": ATOL},
            "relative_residual_frobenius": float(w.weight_delta().norm() /
                                                    w.W_target.norm().clamp_min(1e-8)),
            "roles": [dataclasses.asdict(v) for v in roles],
            "transition_keys": [dataclasses.asdict(k) for k in transition.keys],
            "transition": transition.matrix.tolist(),
            "transition_per_pass": transition.per_pass_matrices.tolist(),
            "torch_version": str(torch.__version__)}


@torch.no_grad()
def score_candidates(native, x, y, seed):
    bpd = wrap(native)
    clean, error = parity(native, bpd, x)
    w = bpd.wrappers[MODULE]
    base = F.cross_entropy(clean.readouts[T - 1][:, 0], y, reduction="none")
    raw, sham = [], []
    g = torch.Generator().manual_seed(seed)
    for c in range(C):
        with bpd.intervene(MODULE, c, passes=None, mode="ablate"):
            pert = capture(bpd, x)
        raw.append(F.cross_entropy(pert.readouts[T - 1][:, 0], y,
                                   reduction="none") - base)
        rotations = sample_per_pass_rms_matched_rotations(
            clean.module_inputs[MODULE], w.V[:, c], ROTATIONS, generator=g)
        effects = []
        for k in range(ROTATIONS):
            with bpd.intervene(MODULE, c, passes=None, mode="override_read",
                               scale=1., read_override=rotations[:, :, k:k+1]):
                pert = capture(bpd, x)
            effects.append(F.cross_entropy(pert.readouts[T - 1][:, 0], y,
                                           reduction="none") - base)
        sham.append(torch.stack(effects).mean(0))
    raw, sham = torch.stack(raw).mean(0), torch.stack(sham).mean(0)
    restored = capture(bpd, x)
    restore = max(delta(clean.boundary_states, restored.boundary_states),
                  delta(clean.readouts, restored.readouts))
    if restore > ATOL or w.intervention is not None:
        raise ValueError("unclean restored candidate model")
    if not all(torch.isfinite(a).all() for a in (base, raw, sham)):
        raise ValueError("nonfinite candidate score")
    return base, raw, sham, {"clean_max_abs": error, "restore_max_abs": restore,
                              "tolerance": ATOL}


def fit(model, x, y, order, batch_size=8):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for ids in order.split(batch_size):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[ids]), y[ids])
        if not torch.isfinite(loss):
            raise ValueError("nonfinite fit loss")
        loss.backward()
        optimizer.step()
    return len(order) // batch_size


@torch.no_grad()
def evaluate(model, x, y):
    logits = model.eval()(x)
    loss = F.cross_entropy(logits, y)
    if not torch.isfinite(loss):
        raise ValueError("nonfinite evaluation")
    return {"correct": int((logits.argmax(-1) == y).sum()),
            "total": len(y), "nll": float(loss)}


def digest_ids(order):
    return hashlib.sha256(json.dumps(order.tolist(), separators=(",", ":"))
                          .encode()).hexdigest()


def digest_examples(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def trial(seed):
    warm_x, warm_y = data(seed * 10 + 1, 64)
    pool_x, pool_y = data(seed * 10 + 2, 256)
    dev_x, dev_y = data(seed * 10 + 3, 128)
    # Guard exact row overlap even though Gaussian examples are continuous.
    rows = [{a.numpy().tobytes() for a in x} for x in (warm_x, pool_x, dev_x)]
    assert all(len(s) == n for s, n in zip(rows, (64, 256, 128)))
    assert all(not (rows[i] & rows[j]) for i, j in ((0, 1), (0, 2), (1, 2)))
    native = new_model(seed)
    warm_steps = fit(native, warm_x, warm_y, torch.arange(len(warm_y)))
    base, raw, sham, check = score_candidates(native, pool_x, pool_y, seed + 10000)
    net = raw - sham
    rng = torch.Generator().manual_seed(seed + 20000)
    perm = torch.randperm(len(pool_y), generator=rng)
    scores = {"loss": base, "bpd_net": net, "shuffled_bpd": net[perm]}
    selected = {"uniform": perm[:128]}
    for arm, score in scores.items():
        selected[arm] = torch.argsort(score, descending=True, stable=True)[:128]
    # Shared positional permutation: selection rather than sorted curriculum.
    order = torch.randperm(128, generator=torch.Generator().manual_seed(seed + 30000))
    results = {}
    for arm in ARMS:
        ids = selected[arm][order]
        assert len(torch.unique(ids)) == 128
        target = copy.deepcopy(native)
        steps = fit(target, pool_x, pool_y, ids)
        assert steps == 16
        results[arm] = {"updates": steps, "presentations": len(ids),
                        "selection_sha256": digest_ids(ids),
                        "result": evaluate(target, dev_x, dev_y)}
    return {"root": seed, "warm_updates": warm_steps,
            "pool_sha256": digest_examples(pool_x), "development_sha256": digest_examples(dev_x),
            "shared_scoring_batch_rollouts": 3 + C * (1 + ROTATIONS),
            "candidate_scores": {"mean_clean_nll": float(base.mean()),
                                 "mean_raw_loss_delta": float(raw.mean()),
                                 "mean_rotation_loss_delta": float(sham.mean()),
                                 "mean_net_loss_delta": float(net.mean())},
            "parity": check, "arms": results}


def train_pilot():
    trials = [trial(seed) for seed in ROOTS]
    paired = {}
    for arm in ("uniform", "loss", "shuffled_bpd"):
        correct = [t["arms"]["bpd_net"]["result"]["correct"] -
                   t["arms"][arm]["result"]["correct"] for t in trials]
        loss = [t["arms"][arm]["result"]["nll"] -
                t["arms"]["bpd_net"]["result"]["nll"] for t in trials]
        paired[arm] = {"bpd_minus_control_correct": correct,
                       "control_minus_bpd_nll": loss,
                       "mean_accuracy_delta": sum(correct) / (128 * len(ROOTS))}
    return {"schema": "bpd.goose.train-pilot.v1",
            "scope": "toy_delayed_xor_public_development",
            "trained_model_roots": len(ROOTS), "passes": T, "components": C,
            "arms": list(ARMS), "pool_size": 256, "development_per_root": 128,
            "warmup_presentations_per_root": 64,
            "selected_presentations_per_arm": 128, "updates_per_arm": 16,
            "equal_budget": "presentations and optimizer steps; common offline score bank",
            "score": "mean over components of all-pass label NLL delta minus clean-RMS rotation delta",
            "rotations_per_component": ROTATIONS,
            "ablation": "zero; no sphere rescale; realized dose not matched",
            "factor_init": "SVD; no learned decomposition or CI",
            "promotion": "PILOT_ONLY",
            "trials": trials, "paired": paired,
            "limitations": ["Four training roots; exploratory development only.",
                "Equal training presentations and steps, not standalone wall-clock compute.",
                "Selection uses frozen warm-up scores; no reinforcement policy or SFT.",
                "Rotation matching is on clean activation RMS, not realized dose.",
                "Do not treat individual examples as independent training roots."],
            "torch_version": str(torch.__version__)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    profile, target = sys.argv[1:]
    if profile not in ("intervene", "train-pilot"):
        raise ValueError("unknown experiment")
    receipt = intervention() if profile == "intervene" else train_pilot()
    with Path(target).open("x", encoding="utf-8") as fp:
        json.dump(receipt, fp, allow_nan=False, sort_keys=True)
