"""BPD-FDN-01: exact finite-state gyms and bounded native attention-TRM fits."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import time

# State s = low + 2*high on the two-bit gyms. Tables map old -> new.
GYMS = {
    "distinction": (2, {"I": (0, 1)}),
    "unary": (2, {"I": (0, 1), "X": (1, 0), "R0": (0, 0), "R1": (1, 1)}),
    "reversible2": (4, {"I": (0, 1, 2, 3), "Xlo": (1, 0, 3, 2),
                        "Xhi": (2, 3, 0, 1), "S": (0, 2, 1, 3)}),
    "irreversible2": (4, {"I": (0, 1, 2, 3), "Xlo": (1, 0, 3, 2),
                          "Xhi": (2, 3, 0, 1), "S": (0, 2, 1, 3),
                          "COPY": (0, 3, 0, 3), "ERASE": (0, 1, 0, 1)}),
    "automaton3": (3, {"I": (0, 1, 2), "C": (1, 2, 0), "S": (1, 0, 2),
                       "R": (0, 0, 0), "M": (0, 0, 2)}),
    "interaction2": (4, {"I": (0, 1, 2, 3), "Xlo": (1, 0, 3, 2),
                         "S": (0, 2, 1, 3), "CX": (0, 3, 2, 1),
                         "ANDhi": (0, 1, 0, 3)}),
}
MAX_WORD = 3  # 0..2 train, 3 development. No confirmation roster.


def then(a, b):
    return tuple(b[x] for x in a)


def words(ops, lengths):
    for length in lengths:
        yield from itertools.product(ops, repeat=length)


def transition(n, ops, word):
    table = tuple(range(n))
    for op in word:
        table = then(table, ops[op])
    return table


def cases(gym, split):
    n, ops = GYMS[gym]
    lengths = {"train": range(3), "development": (3,)}[split]
    for word in words(ops, lengths):
        for start in range(n):
            target = start
            for op in word:
                target = ops[op][target]
            # 0 = padding/query, 1..4 = state symbols, 5..10 = operations.
            tokens = [start + 1] + [5 + list(ops).index(op) for op in word]
            tokens += [0] * (MAX_WORD + 2 - len(tokens))
            yield (word, start, target, tokens)


def audit():
    result = {}
    for name, (n, ops) in GYMS.items():
        ident = tuple(range(n))
        assert ops["I"] == ident
        assert len(ops) <= 6
        assert all(len(t) == n and all(0 <= x < n for x in t) for t in ops.values())
        monoid = {ident}
        while True:
            closure = monoid | {then(a, b) for a in monoid for b in ops.values()}
            if closure == monoid:
                break
            monoid = closure
        assert all(then(a, b) in monoid for a in monoid for b in monoid)
        assert all(then(then(a, b), c) == then(a, then(b, c))
                   for a in monoid for b in monoid for c in monoid)
        train, dev = list(cases(name, "train")), list(cases(name, "development"))
        assert {r[0] for r in train}.isdisjoint(r[0] for r in dev)
        assert {tuple(r[3]) for r in train}.isdisjoint(tuple(r[3]) for r in dev)
        for word, start, target, tokens in train + dev:
            assert transition(n, ops, word)[start] == target
            assert len(tokens) == MAX_WORD + 2 and tokens[-1] == 0
        train_maps = {transition(n, ops, r[0]) for r in train}
        dev_maps = {transition(n, ops, r[0]) for r in dev}
        result[name] = {
            "states": n, "generators": len(ops), "monoid_size": len(monoid),
            "train_cases": len(train), "development_cases": len(dev),
            "train_words": len({r[0] for r in train}),
            "development_words": len({r[0] for r in dev}),
            "shared_transition_tables": len(train_maps & dev_maps),
            "development_only_tables": len(dev_maps - train_maps),
        }
    u = GYMS["unary"][1]
    assert then(u["X"], u["X"]) == u["I"]
    assert then(u["R0"], u["R0"]) == u["R0"]
    assert then(u["R0"], u["X"]) != then(u["X"], u["R0"])
    v = GYMS["irreversible2"][1]
    for s in range(4):
        lo, hi = s & 1, s >> 1
        assert v["S"][s] == hi + 2 * lo
        assert v["COPY"][s] == 3 * lo
        assert v["ERASE"][s] == lo
        assert GYMS["interaction2"][1]["CX"][s] == lo + 2 * (hi ^ lo)
        assert GYMS["interaction2"][1]["ANDhi"][s] == lo + 2 * (hi & lo)
    assert result["unary"]["monoid_size"] == 4
    assert result["reversible2"]["monoid_size"] == 8
    assert result["automaton3"]["monoid_size"] == 27
    return result


def fit(gym, seed, steps, out):
    """One exploratory CPU model root; no causal or confirmation verdict."""
    import torch
    import torch.nn.functional as F
    from mechinterp.loopscope02.scripts.trm_sudoku import PureSudokuTRM

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    n, _ = GYMS[gym]
    train, dev = list(cases(gym, "train")), list(cases(gym, "development"))
    model = PureSudokuTRM(hidden_size=32, num_heads=4, l_layers=1,
                          h_cycles=1, l_cycles=1, puzzle_emb_len=1,
                          seq_len=MAX_WORD + 2).cpu().float()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    depth = 2

    def forward(rows):
        x = torch.tensor([r[3] for r in rows], dtype=torch.long)
        y = torch.tensor([r[2] + 1 for r in rows], dtype=torch.long)
        emb = model.encode_inputs(x)
        h, l = model.init_states(len(rows))
        for _ in range(depth):
            h, l = model.act_step(h, l, emb)
        return model.lm_head(h[:, -1]), y, h, l

    start = time.monotonic()
    losses = []
    for _ in range(steps):
        batch = [rng.choice(train) for _ in range(16)]
        logits, y, _, _ = forward(batch)
        loss = F.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
    model.eval()
    rows, hs, ls = [], [], []
    with torch.no_grad():
        for i in range(0, len(dev), 32):
            batch = dev[i:i + 32]
            logits, y, h, l = forward(batch)
            if not all(torch.isfinite(t).all() for t in (logits, h, l)):
                raise RuntimeError("nonfinite capture")
            hs.append(h.cpu())
            ls.append(l.cpu())
            for r, logit, target in zip(batch, logits.tolist(), y.tolist()):
                pred = max(range(11), key=logit.__getitem__)
                rows.append({"word": r[0], "start": r[1], "target_token": target,
                             "prediction": pred, "full_logits": logit})
    out.mkdir(parents=True, exist_ok=False)
    torch.save({"H": torch.cat(hs), "L": torch.cat(ls),
                "checkpoint": model.state_dict()}, out / "capture.pt")
    receipt = {"scope": "exploratory development, one model root", "gym": gym,
               "seed": seed, "steps": steps, "depth": depth, "device": "cpu",
               "torch": str(torch.__version__), "threads": torch.get_num_threads(),
               "parameters": sum(p.numel() for p in model.parameters()),
               "losses": losses, "development_rows": rows,
               "exact_correct": sum(r["prediction"] == r["target_token"] for r in rows),
               "identity_correct": sum(r["start"] + 1 == r["target_token"] for r in rows),
               "invalid_predictions": sum(not 1 <= r["prediction"] <= n for r in rows),
               "seconds": time.monotonic() - start,
               "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "capture_sha256": hashlib.sha256((out / "capture.pt").read_bytes()).hexdigest()}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gym", choices=GYMS)
    parser.add_argument("--seed", type=int, default=1260801)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.gym is None:
        print(json.dumps(audit(), indent=2, sort_keys=True))
    elif args.out is None or not 1 <= args.steps <= 128:
        parser.error("fit requires a new --out directory and 1..128 steps")
    else:
        fit(args.gym, args.seed, args.steps, args.out)


if __name__ == "__main__":
    main()
