"""Build a MATH training subset whose (subject x level) distribution is aligned
with MATH-500, then emit a single jsonl consumed by the `math` experiment pipeline.

Output layout (mirrors the gsm8k pipeline's index-based train/test split):
    first  N  records  -> stratified train sample drawn from the 7500 MATH train pool
    remaining records  -> the full MATH-500 test set (eval)
so downstream code only needs `train_set_size = N` to recover both halves.
"""

import os
import json
import math
import random
import argparse
import collections

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SUBJECTS = [
    "algebra", "intermediate_algebra", "number_theory", "precalculus",
    "counting_and_probability", "prealgebra", "geometry",
]
VALID_LEVELS = {"1", "2", "3", "4", "5"}


def norm_level(level):
    return str(level).replace("Level", "").strip()


def last_boxed_content(s):
    """Return the content of the last \\boxed{...} in s, or None."""
    idx = s.rfind("\\boxed")
    if idx < 0:
        return None
    i = s.find("{", idx)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j]
    return None


def load_train_pool(math_dir):
    frames = [
        pd.read_parquet(os.path.join(math_dir, s, "train-00000-of-00001.parquet"))
        for s in SUBJECTS
    ]
    df = pd.concat(frames, ignore_index=True)
    records = []
    for _, r in df.iterrows():
        lvl = norm_level(r["level"])
        if lvl not in VALID_LEVELS:          # drops the 2 "Level ?" junk rows
            continue
        ans = last_boxed_content(r["solution"])
        if ans is None:                       # no extractable ground-truth answer
            continue
        records.append({
            "problem": r["problem"],
            "solution": r["solution"],
            "answer": ans,
            "level": lvl,
            "type": r["type"],
            "split": "train",
        })
    return records


def load_math500(m500_path):
    rows = [json.loads(l) for l in open(m500_path, encoding="utf-8")]
    out = []
    for r in rows:
        out.append({
            "problem": r["problem"],
            "solution": r["solution"],
            "answer": r["answer"],
            "level": norm_level(r["level"]),
            "type": r["subject"],
            "unique_id": r.get("unique_id"),
            "split": "test",
        })
    return out


def largest_remainder_alloc(cell_counts, total, n):
    """Allocate exactly n slots across cells proportional to cell_counts."""
    quotas = {k: v / total * n for k, v in cell_counts.items()}
    alloc = {k: int(math.floor(q)) for k, q in quotas.items()}
    remaining = n - sum(alloc.values())
    order = sorted(cell_counts, key=lambda k: quotas[k] - alloc[k], reverse=True)
    for k in order[:remaining]:
        alloc[k] += 1
    return alloc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--math_dir", default=os.path.join(HERE, "MATH"))
    ap.add_argument("--math500", default=os.path.join(HERE, "MATH500", "test.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "math", "math.jsonl"))
    ap.add_argument("--n", type=int, default=90, help="train sample size")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)

    test_set = load_math500(args.math500)
    pool = load_train_pool(args.math_dir)

    # target (subject, level) distribution read straight off MATH-500
    target = collections.Counter((r["type"], r["level"]) for r in test_set)
    alloc = largest_remainder_alloc(target, len(test_set), args.n)

    # bucket the train pool by cell, then sample per allocation
    buckets = collections.defaultdict(list)
    for r in pool:
        buckets[(r["type"], r["level"])].append(r)

    train_sample = []
    for cell, k in alloc.items():
        avail = buckets.get(cell, [])
        if k > len(avail):
            raise RuntimeError(f"pool short on {cell}: need {k}, have {len(avail)}")
        random.shuffle(avail)
        train_sample.extend(avail[:k])
    random.shuffle(train_sample)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in train_sample + test_set:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- report: sampled train vs MATH-500 distribution ----
    def pct(counter, keyf, keys):
        tot = sum(counter.values())
        return {k: f"{counter.get(k, 0)}({counter.get(k, 0)/tot*100:4.1f}%)" for k in keys}

    subs_order = ["Algebra", "Intermediate Algebra", "Prealgebra", "Number Theory",
                  "Precalculus", "Geometry", "Counting & Probability"]
    lvls = ["1", "2", "3", "4", "5"]
    tr_sub = collections.Counter(r["type"] for r in train_sample)
    te_sub = collections.Counter(r["type"] for r in test_set)
    tr_lvl = collections.Counter(r["level"] for r in train_sample)
    te_lvl = collections.Counter(r["level"] for r in test_set)

    print(f"train sample N={len(train_sample)} | test (MATH-500) N={len(test_set)}")
    print(f"written -> {args.out}  (first {len(train_sample)} are train)")
    print("\nSUBJECT   train vs MATH-500")
    for s in subs_order:
        print(f"  {s[:22]:<22} {pct(tr_sub,None,[s])[s]:>12}  vs {pct(te_sub,None,[s])[s]:>12}")
    print("LEVEL     train vs MATH-500")
    for l in lvls:
        print(f"  L{l:<21} {pct(tr_lvl,None,[l])[l]:>12}  vs {pct(te_lvl,None,[l])[l]:>12}")


if __name__ == "__main__":
    main()
