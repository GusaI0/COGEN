#!/usr/bin/env python
"""Dump {role: strength} where strength = standalone reliability """
import argparse, json, os
from collections import defaultdict

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signals_dir", required=True, help="<pool>/trace_signals")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_alone", type=int, default=30)
    ap.add_argument("--drop_below", type=float, default=0.0,
                    help="Drop roles with strength below this (0 = keep all).")
    ap.add_argument("--clip_low", type=float, default=0.0,
                    help="Clip strengths below this value (0 = off).")
    ap.add_argument("--clip_low_to_min", type=float, default=0.0,
                    help="Floor low strengths to the per-set minimum (0 = off).")
    ap.add_argument("--clip_decimals", type=int, default=2,
                    help="Decimal places for the --clip_low_to_min floor's round-down (default 2).")
    a = ap.parse_args()
    alone = defaultdict(lambda: [0, 0]); overall = defaultdict(lambda: [0, 0])
    with open(os.path.join(a.signals_dir, "node_signals.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("agent_is_correct") is None:
                continue
            role = r["role"]; ok = int(r["agent_is_correct"])
            overall[role][0] += ok; overall[role][1] += 1
            indeg = (r.get("spatial_source_count") or 0) + (r.get("temporal_source_count") or 0)
            if indeg == 0:
                alone[role][0] += ok; alone[role][1] += 1
    strength = {}
    for role in overall:
        if alone[role][1] >= a.min_alone:
            strength[role] = round(alone[role][0] / alone[role][1], 4)
        else:
            strength[role] = round(overall[role][0] / max(overall[role][1], 1), 4)
    if a.drop_below > 0.0:
        dropped = {r: v for r, v in strength.items() if v < a.drop_below}
        strength = {r: v for r, v in strength.items() if v >= a.drop_below}
        if dropped:
            print(f"dropped (< {a.drop_below}, will fall back to neutral 0.5 in model.sample):",
                  json.dumps(dropped, ensure_ascii=False))
    if a.clip_low > 0.0:
        clipped = {r: v for r, v in strength.items() if v < a.clip_low}
        strength = {r: (a.clip_low if v < a.clip_low else v) for r, v in strength.items()}
        if clipped:
            print(f"clipped up to floor {a.clip_low} (kept in file, no 0.5 fallback):",
                  json.dumps(clipped, ensure_ascii=False))
    if a.clip_low_to_min > 0.0:
        import math
        above = [v for r, v in strength.items() if v >= a.clip_low_to_min]
        outliers = {r: v for r, v in strength.items() if v < a.clip_low_to_min}
        if above and outliers:
            scale = 10 ** a.clip_decimals
            floor = math.floor(min(above) * scale) / scale   # weakest measured, rounded DOWN
            strength = {r: (floor if v < a.clip_low_to_min else v) for r, v in strength.items()}
            print(f"clip_low_to_min: outliers {json.dumps(outliers, ensure_ascii=False)} -> auto floor "
                  f"{floor} (= floor(min measured {min(above)}, {a.clip_decimals}dp))")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(strength, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("role strength (p_alone):", json.dumps(strength, ensure_ascii=False))
    print("wrote", a.out)

if __name__ == "__main__":
    main()
