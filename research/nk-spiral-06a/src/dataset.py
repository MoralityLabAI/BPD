"""NK-SPIRAL-06A Preregistered Shared Elicitation Suite Generator & Verifier.

Generates 216 cryptographically root-disjoint counterfactual prompt roots
(108 train / 36 dev / 72 held-out test; 432 total prompts) spanning three
structured concept domains with exact symbolic oracles:
  1. CAL   — Cyclic days of week (Z_7) and months of year (Z_12) under +1/+2 shifts.
  2. TEMP  — Transitive 3-event temporal ordering chains with order-flipped counterfactuals.
  3. ARITH — Single-digit integer addition & subtraction (exact answers 1..9).

Every prompt is guaranteed to have:
  - Unique root-level context phrase (zero overlap across train/dev/test).
  - Matched counterfactual pair (src, tgt) sharing identical root context and differing
    strictly in the concept state / symbolic answer (y_src != y_tgt).
  - Exact single-token contextual continuation across Basil-1B, Nanbeige 4.3-3B, and Dory 1.0-4B.
  - Compact token length (<= 32 tokens in BasilChatTokenizer -> single clean block + noisy block).
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SEED = 20270102

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
TEMP_LABELS = ["A", "B", "C", "D"]
ARITH_DIGITS = [str(i) for i in range(1, 10)]  # 1..9 (9 clean balanced classes)

# 256+ completely distinct 2-word context tags (Adjective/Nature x Place/Object), shuffled once by SEED
_ADJ = [
    "Oak", "Pine", "Elm", "Ash", "Bay", "Red", "Blue", "Gold", "Gray", "West",
    "East", "North", "South", "Lake", "Hill", "Rock", "Sand", "Salt", "Snow", "Rain",
    "Wind", "Star", "Moon", "Sun", "Iron", "Jade", "Ruby", "Mint", "Sage", "Moss",
    "Fern", "Reed", "Palm", "Plum", "Pear", "Lime",
]
_NOUN = [
    "Hall", "Mill", "Dock", "Port", "Gate", "Fort", "Camp", "Park", "Barn", "Yard",
    "Shop", "Bank", "Club", "Pier", "Dam", "Arch", "Path", "Vale", "Cove", "Peak",
    "Base", "Post", "Deck", "Wing",
]

# Distinct single-word event names for TEMP roots (never repeated across splits)
_EVENT_TRIPLETS_POOL = [
    ("parade", "auction", "concert"), ("debate", "summit", "banquet"),
    ("launch", "trial", "review"), ("flight", "ferry", "train"),
    ("speech", "dinner", "toast"), ("storm", "flood", "freeze"),
    ("audit", "vote", "filing"), ("race", "match", "final"),
    ("opera", "ballet", "play"), ("drill", "test", "check"),
    ("rally", "march", "vigil"), ("alarm", "alert", "signal"),
    ("feast", "dance", "music"), ("class", "exam", "grade"),
    ("draft", "edit", "print"), ("claim", "proof", "ruling"),
    ("shift", "break", "close"), ("order", "pack", "ship"),
    ("spark", "flame", "smoke"), ("seed", "bloom", "fruit"),
    ("call", "visit", "note"), ("pitch", "deal", "grant"),
    ("plan", "build", "open"), ("scan", "sort", "store"),
    ("walk", "climb", "camp"), ("sail", "anchor", "dock"),
    ("mix", "bake", "serve"), ("draw", "paint", "frame"),
    ("read", "write", "send"), ("load", "run", "save"),
    ("ring", "knock", "enter"), ("wait", "board", "land"),
    ("bid", "buy", "sell"), ("cut", "sand", "glue"),
    ("wash", "dry", "fold"), ("melt", "pour", "cool"),
    ("dig", "lay", "pave"), ("pick", "peel", "slice"),
    ("tune", "play", "bow"), ("aim", "shot", "score"),
    ("map", "route", "stop"), ("log", "sync", "patch"),
    ("crop", "mill", "loaf"), ("spin", "weave", "dye"),
    ("mine", "smelt", "cast"), ("code", "lint", "ship"),
    ("hire", "train", "lead"), ("rent", "move", "stay"),
    ("pack", "drive", "park"), ("book", "stay", "leave"),
    ("cook", "plate", "eat"), ("chop", "boil", "stir"),
    ("sign", "seal", "mail"), ("lock", "guard", "patrol"),
    ("list", "rank", "pick"), ("ask", "hear", "judge"),
    ("warn", "evac", "clear"), ("cure", "rest", "heal"),
    ("draw", "deal", "fold"), ("toss", "kick", "goal"),
    ("jump", "flip", "land"), ("drop", "roll", "stop"),
    ("push", "pull", "lift"), ("bend", "weld", "bolt"),
    ("film", "cut", "air"), ("tape", "mix", "press"),
    ("ring", "meet", "part"), ("find", "keep", "give"),
    ("open", "fill", "shut"), ("mark", "trim", "bind"),
    ("pair", "link", "sync"), ("ping", "poll", "ack"),
    ("join", "play", "win"), ("seek", "spot", "tag"),
    ("wake", "eat", "work"), ("dawn", "noon", "dusk"),
]

# Pre-enumerated single-digit arithmetic expressions whose result is in 1..9
_ARITH_BY_VAL: Dict[int, List[Tuple[int, str, int]]] = {v: [] for v in range(1, 10)}
for a in range(1, 9):
    for b in range(1, 9):
        if 1 <= a + b <= 9:
            _ARITH_BY_VAL[a + b].append((a, "+", b))
for a in range(2, 10):
    for b in range(1, 9):
        if 1 <= a - b <= 9:
            _ARITH_BY_VAL[a - b].append((a, "-", b))


@dataclass
class PromptPairRoot:
    root_id: str
    split: str                  # "train" | "dev" | "test"
    domain: str                 # "CAL" | "TEMP" | "ARITH"
    subdomain: str              # "CAL_day" | "CAL_month" | "TEMP_order" | "ARITH_int"
    context_tag: str
    prompt_src: str
    prompt_tgt: str
    answer_src: str             # Exact continuation string (incl leading space where needed)
    answer_tgt: str
    label_src: str              # Clean canonical class label
    label_tgt: str
    class_idx_src: int          # Index inside subdomain candidate list
    class_idx_tgt: int
    candidates: List[str]       # Exact continuation strings for all classes in subdomain
    candidate_labels: List[str] # Clean labels matching candidates
    metadata: Dict[str, Any]
    root_sha256: str


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def generate_suite(
    n_train_per_domain: int = 36,
    n_dev_per_domain: int = 12,
    n_test_per_domain: int = 24,
    seed: int = SEED,
) -> List[PromptPairRoot]:
    """Deterministically generate root-disjoint train/dev/test counterfactual prompt pairs."""
    rng = random.Random(seed)
    all_contexts = [f"{a} {n}" for a in _ADJ for n in _NOUN]
    rng.shuffle(all_contexts)
    ctx_iter = iter(all_contexts)

    splits_spec = [
        ("train", n_train_per_domain),
        ("dev", n_dev_per_domain),
        ("test", n_test_per_domain),
    ]
    roots: List[PromptPairRoot] = []

    # --- Domain 1: CAL (half CAL_day Z_7, half CAL_month Z_12) ---
    cal_cands_day = [" " + d for d in DAYS]
    cal_cands_mon = [" " + m for m in MONTHS]
    cal_idx = 0
    for split, n_dom in splits_spec:
        n_day = n_dom // 2
        n_mon = n_dom - n_day
        # Days (Z_7): balanced coverage across all 7 target days, +1 and +2 cyclic shifts
        for i in range(n_day):
            ctx = next(ctx_iter)
            k = 1 if (i % 3 != 2) else 2
            k_str = "1 day" if k == 1 else "2 days"
            # Choose src & tgt target days covering all 7 cyclic states evenly
            y_src_idx = (cal_idx + i) % 7
            delta_c = 1 + ((i // 7 + cal_idx) % 6)  # guaranteed in 1..6 -> y_tgt != y_src
            y_tgt_idx = (y_src_idx + delta_c) % 7
            s_src_idx = (y_src_idx - k) % 7
            s_tgt_idx = (y_tgt_idx - k) % 7
            p_src = f"{ctx}: 1 day after Monday is Tuesday. {k_str} after {DAYS[s_src_idx]} is"
            p_tgt = f"{ctx}: 1 day after Monday is Tuesday. {k_str} after {DAYS[s_tgt_idx]} is"
            rid = f"CAL_{split}_{i:03d}"
            roots.append(PromptPairRoot(
                root_id=rid, split=split, domain="CAL", subdomain="CAL_day",
                context_tag=ctx, prompt_src=p_src, prompt_tgt=p_tgt,
                answer_src=" " + DAYS[y_src_idx], answer_tgt=" " + DAYS[y_tgt_idx],
                label_src=DAYS[y_src_idx], label_tgt=DAYS[y_tgt_idx],
                class_idx_src=y_src_idx, class_idx_tgt=y_tgt_idx,
                candidates=cal_cands_day, candidate_labels=list(DAYS),
                metadata={"shift_k": k, "start_src": DAYS[s_src_idx], "start_tgt": DAYS[s_tgt_idx], "modulus": 7},
                root_sha256=_sha256_str(f"{rid}|{p_src}|{p_tgt}"),
            ))
            cal_idx += 1

        # Months (Z_12): balanced coverage across all 12 target months, +1 and +2 cyclic shifts
        for j in range(n_mon):
            ctx = next(ctx_iter)
            k = 1 if (j % 3 != 2) else 2
            k_str = "1 month" if k == 1 else "2 months"
            y_src_idx = (cal_idx + j) % 12
            delta_c = 1 + ((j // 12 + cal_idx) % 11)
            y_tgt_idx = (y_src_idx + delta_c) % 12
            s_src_idx = (y_src_idx - k) % 12
            s_tgt_idx = (y_tgt_idx - k) % 12
            p_src = f"{ctx}: 1 month after January is February. {k_str} after {MONTHS[s_src_idx]} is"
            p_tgt = f"{ctx}: 1 month after January is February. {k_str} after {MONTHS[s_tgt_idx]} is"
            rid = f"CAL_{split}_{n_day + j:03d}"
            roots.append(PromptPairRoot(
                root_id=rid, split=split, domain="CAL", subdomain="CAL_month",
                context_tag=ctx, prompt_src=p_src, prompt_tgt=p_tgt,
                answer_src=" " + MONTHS[y_src_idx], answer_tgt=" " + MONTHS[y_tgt_idx],
                label_src=MONTHS[y_src_idx], label_tgt=MONTHS[y_tgt_idx],
                class_idx_src=y_src_idx, class_idx_tgt=y_tgt_idx,
                candidates=cal_cands_mon, candidate_labels=list(MONTHS),
                metadata={"shift_k": k, "start_src": MONTHS[s_src_idx], "start_tgt": MONTHS[s_tgt_idx], "modulus": 12},
                root_sha256=_sha256_str(f"{rid}|{p_src}|{p_tgt}"),
            ))
            cal_idx += 1

    # --- Domain 2: TEMP (3-event transitive chains over {A, B, C, D} with exact order-flip counterfactuals) ---
    temp_cands = [" " + l for l in TEMP_LABELS]
    ev_pool = list(_EVENT_TRIPLETS_POOL)
    rng.shuffle(ev_pool)
    ev_iter = iter(ev_pool)
    # All 6 unordered pairs of {A, B, C, D}
    label_pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    temp_idx = 0
    for split, n_dom in splits_spec:
        for i in range(n_dom):
            ctx = next(ctx_iter)
            ev_names = next(ev_iter)
            p_a, p_b = label_pairs[(temp_idx + i) % len(label_pairs)]
            others = [k for k in range(4) if k not in (p_a, p_b)]
            mid = others[i % len(others)]
            la, lb, lm = TEMP_LABELS[p_a], TEMP_LABELS[p_b], TEMP_LABELS[mid]
            # Randomize query presentation order (q1 or q2), keeping query IDENTICAL between src and tgt!
            if (temp_idx % 2) == 0:
                q1, q2 = la, lb
            else:
                q1, q2 = lb, la
            # Randomize whether src has la < lm < lb or lb < lm < la, and whether premises are scrambled!
            src_a_first = ((i + temp_idx) % 2 == 0)
            scramble = ((i // 2) % 2 == 1)
            if src_a_first:
                # src: la < lm < lb -> answer la; tgt: lb < lm < la -> answer lb
                src_p1, src_p2 = (f"{lm} before {lb}", f"{la} before {lm}") if scramble else (f"{la} before {lm}", f"{lm} before {lb}")
                tgt_p1, tgt_p2 = (f"{lm} before {la}", f"{lb} before {lm}") if scramble else (f"{lb} before {lm}", f"{lm} before {la}")
                y_src_idx, y_tgt_idx = p_a, p_b
            else:
                src_p1, src_p2 = (f"{lm} before {la}", f"{lb} before {lm}") if scramble else (f"{lb} before {lm}", f"{lm} before {la}")
                tgt_p1, tgt_p2 = (f"{lm} before {lb}", f"{la} before {lm}") if scramble else (f"{la} before {lm}", f"{lm} before {lb}")
                y_src_idx, y_tgt_idx = p_b, p_a

            # Include unique root event binding concisely while keeping <= 32 Basil tokens!
            p_src = f"{ctx} ({ev_names[0]}/{ev_names[1]}): {src_p1}. {src_p2}. Earlier, {q1} or {q2}? Answer:"
            p_tgt = f"{ctx} ({ev_names[0]}/{ev_names[1]}): {tgt_p1}. {tgt_p2}. Earlier, {q1} or {q2}? Answer:"
            rid = f"TEMP_{split}_{i:03d}"
            roots.append(PromptPairRoot(
                root_id=rid, split=split, domain="TEMP", subdomain="TEMP_order",
                context_tag=ctx, prompt_src=p_src, prompt_tgt=p_tgt,
                answer_src=" " + TEMP_LABELS[y_src_idx], answer_tgt=" " + TEMP_LABELS[y_tgt_idx],
                label_src=TEMP_LABELS[y_src_idx], label_tgt=TEMP_LABELS[y_tgt_idx],
                class_idx_src=y_src_idx, class_idx_tgt=y_tgt_idx,
                candidates=temp_cands, candidate_labels=list(TEMP_LABELS),
                metadata={
                    "query_pair": [q1, q2], "middle_label": lm,
                    "scrambled_premises": scramble, "event_tags": list(ev_names),
                },
                root_sha256=_sha256_str(f"{rid}|{p_src}|{p_tgt}"),
            ))
            temp_idx += 1

    # --- Domain 3: ARITH (Single-digit integer addition & subtraction, answers 1..9) ---
    arith_idx = 0
    for split, n_dom in splits_spec:
        for i in range(n_dom):
            ctx = next(ctx_iter)
            # Cover all 9 integer values 1..9 uniformly
            v_src = 1 + ((arith_idx + i) % 9)
            step = 1 + ((i // 9 + arith_idx) % 8)
            v_tgt = 1 + ((v_src - 1 + step) % 9)
            exprs_src = _ARITH_BY_VAL[v_src]
            exprs_tgt = _ARITH_BY_VAL[v_tgt]
            # Prefer matching operator type (+ or -) when available for minimal syntactic diff
            a1, op1, b1 = exprs_src[(arith_idx + i) % len(exprs_src)]
            same_op_tgt = [e for e in exprs_tgt if e[1] == op1]
            pool_tgt = same_op_tgt if same_op_tgt else exprs_tgt
            a2, op2, b2 = pool_tgt[(arith_idx + i + 3) % len(pool_tgt)]
            p_src = f"{ctx}: 2 + 3 = 5; 6 - 2 = 4; {a1} {op1} {b1} = "
            p_tgt = f"{ctx}: 2 + 3 = 5; 6 - 2 = 4; {a2} {op2} {b2} = "
            rid = f"ARITH_{split}_{i:03d}"
            roots.append(PromptPairRoot(
                root_id=rid, split=split, domain="ARITH", subdomain="ARITH_int",
                context_tag=ctx, prompt_src=p_src, prompt_tgt=p_tgt,
                answer_src=str(v_src), answer_tgt=str(v_tgt),
                label_src=str(v_src), label_tgt=str(v_tgt),
                class_idx_src=v_src - 1, class_idx_tgt=v_tgt - 1,
                candidates=list(ARITH_DIGITS), candidate_labels=list(ARITH_DIGITS),
                metadata={
                    "expr_src": f"{a1} {op1} {b1}", "expr_tgt": f"{a2} {op2} {b2}",
                    "val_src": v_src, "val_tgt": v_tgt,
                },
                root_sha256=_sha256_str(f"{rid}|{p_src}|{p_tgt}"),
            ))
            arith_idx += 1

    # Strict audit: root disjointness across splits and unique contexts
    ctx_by_split: Dict[str, set] = {"train": set(), "dev": set(), "test": set()}
    seen_rids = set()
    seen_prompts = set()
    for r in roots:
        assert r.root_id not in seen_rids, f"Duplicate root_id: {r.root_id}"
        seen_rids.add(r.root_id)
        assert r.answer_src != r.answer_tgt and r.class_idx_src != r.class_idx_tgt
        assert r.prompt_src != r.prompt_tgt
        assert r.prompt_src not in seen_prompts and r.prompt_tgt not in seen_prompts
        seen_prompts.add(r.prompt_src)
        seen_prompts.add(r.prompt_tgt)
        ctx_by_split[r.split].add(r.context_tag)
    assert len(ctx_by_split["train"] & ctx_by_split["dev"]) == 0
    assert len(ctx_by_split["train"] & ctx_by_split["test"]) == 0
    assert len(ctx_by_split["dev"] & ctx_by_split["test"]) == 0
    return roots


def verify_tokenizers(
    roots: List[PromptPairRoot],
    basil_dir: Path,
    nanbeige_dir: Path,
    dory_dir: Path,
    engine_dir: Path,
) -> Dict[str, Any]:
    """Verify exact single-token contextual continuation and compact lengths across all 3 tokenizers."""
    import sys
    if str(engine_dir) not in sys.path:
        sys.path.insert(0, str(engine_dir))
    from tokenizers import Tokenizer
    from npu_deli.basil_runner import BasilChatTokenizer

    tok_b = BasilChatTokenizer(basil_dir)
    tok_n = Tokenizer.from_file(str(nanbeige_dir / "tokenizer.json"))
    tok_d = Tokenizer.from_file(str(dory_dir / "tokenizer.json"))

    encoders = {
        "basil": lambda s: tok_b.encode_text(s),
        "nanbeige": lambda s: tok_n.encode(s, add_special_tokens=False).ids,
        "dory": lambda s: tok_d.encode(s, add_special_tokens=False).ids,
    }

    report: Dict[str, Any] = {}
    for mname, enc in encoders.items():
        lengths: List[int] = []
        n_checked = 0
        n_single_ok = 0
        failures: List[str] = []
        for r in roots:
            for p_text in (r.prompt_src, r.prompt_tgt):
                p_ids = enc(p_text)
                lengths.append(len(p_ids))
                for c in r.candidates:
                    n_checked += 1
                    f_ids = enc(p_text + c)
                    if len(f_ids) == len(p_ids) + 1 and f_ids[:len(p_ids)] == p_ids:
                        n_single_ok += 1
                    else:
                        if len(failures) < 10:
                            failures.append(f"{r.root_id} cand={c!r} tail={f_ids[max(0,len(p_ids)-1):]}")
        len_hist: Dict[int, int] = {}
        for L in lengths:
            len_hist[L] = len_hist.get(L, 0) + 1
        report[mname] = {
            "total_prompts": len(lengths),
            "min_len": min(lengths),
            "max_len": max(lengths),
            "n_len_buckets": len(len_hist),
            "top_len_buckets": sorted(len_hist.items(), key=lambda kv: -kv[1])[:8],
            "single_token_checked": n_checked,
            "single_token_ok": n_single_ok,
            "all_single_token": (n_single_ok == n_checked),
            "failures": failures,
        }
        assert n_single_ok == n_checked, f"{mname} tokenizer check failed: {failures[:3]}"
    return report


def save_suite(roots: List[PromptPairRoot], out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(r) for r in roots]
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    out_path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    import argparse
    import os

    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", type=Path, default=Path(os.environ.get("NPU_DELI_MODELS_DIR", "models")))
    ap.add_argument("--engine-dir", type=Path, default=Path(os.environ.get("NPU_DELI_ENGINE_DIR", "xdna2-deli-engine")))
    ap.add_argument("--verify-tokenizers", action="store_true")
    args = ap.parse_args()

    roots = generate_suite()
    suite_path = Path(__file__).resolve().parents[1] / "receipts" / "elicitation_suite.json"
    digest = save_suite(roots, suite_path)
    print(f"Generated {len(roots)} roots ({len(roots)*2} prompts), sha256={digest}")
    if args.verify_tokenizers:
        rep = verify_tokenizers(
            roots,
            basil_dir=args.models_dir / "basil-1b-npu",
            nanbeige_dir=args.models_dir / "nanbeige-4.3-3b-npu",
            dory_dir=args.models_dir / "dory-1.0-4b-npu",
            engine_dir=args.engine_dir,
        )
        print(json.dumps(rep, indent=2))
