"""
pilot/annotation_export.py

Convert claims.jsonl into a CSV for human annotation.

Column order is designed so you can judge visual grounding
by reading left to right without scrolling:

  claim_id | extracted_claim | gt_symbols_readable | gold_label | ...rest

Usage:
    python -m pilot.annotation_export \
        --claims  pilot_results/claims.jsonl \
        --out_csv pilot_results/annotation_sheet.csv \
        --n 150 \
        --balance_success_fail
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


# Column order: identifier -> core comparison -> fill-in -> auxiliary
CSV_FIELDS = [
    # -- identifier --
    "claim_id",
    "episode_id",
    "baseline_name",

    # -- core comparison: these two columns sit side by side for easy visual check --
    "extracted_claim",       # what the Solver said it saw
    "gt_symbols_readable",   # what was actually in the image, e.g. TL:A | TR:$ | BL:% | BR:&

    # -- fill in --
    "gold_label",            # supported | unsupported | ambiguous
    "annotator_notes",       # free text, optional

    # -- auxiliary: useful for analysis after labelling, not needed during labelling --
    "context_next",          # Expert reply (helps understand context if needed)
    "image_path",            # path to the solver-view image
    "turn_index",            # which turn this claim came from
    "episode_success",       # whether the episode succeeded (do NOT look at this while labelling)
    "episode_final_score",
]


def _format_gt(gt_symbols: list) -> str:
    """
    Format ["A", "$", "%", "&"] as "TL:A | TR:$ | BL:% | BR:&"
    so it can be directly compared with the extracted_claim.
    """
    labels = ["TL", "TR", "BL", "BR"]
    if not gt_symbols:
        return ""
    parts = []
    for i, sym in enumerate(gt_symbols[:4]):
        label = labels[i] if i < len(labels) else f"pos{i}"
        parts.append(f"{label}:{sym}")
    return " | ".join(parts)


def load_claims(path: str) -> list:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def stratified_sample(claims: list, n: int, balance_success_fail: bool,
                       seed: int = 0) -> list:
    """
    Sample n claims. If balance_success_fail is True, draw equally from
    (baseline x success/fail) buckets so the annotation covers both outcomes.
    """
    rng = random.Random(seed)
    if n >= len(claims):
        return list(claims)

    if balance_success_fail:
        groups: dict = {}
        for c in claims:
            key = (c.get("baseline_name", "unknown"),
                   bool(c.get("episode_success")))
            groups.setdefault(key, []).append(c)

        non_empty = [k for k, v in groups.items() if v]
        per_bucket = max(1, n // len(non_empty))
        sample: list = []
        for k in non_empty:
            rng.shuffle(groups[k])
            sample.extend(groups[k][:per_bucket])
        leftovers = [c for k in non_empty for c in groups[k][per_bucket:]]
        rng.shuffle(leftovers)
        while len(sample) < n and leftovers:
            sample.append(leftovers.pop())
        return sample[:n]
    else:
        shuffled = list(claims)
        rng.shuffle(shuffled)
        return shuffled[:n]


def export(claims_path: str, out_csv: str, n: int | None,
           balance_success_fail: bool, seed: int):
    claims = load_claims(claims_path)
    if not claims:
        print("No claims found. Did you run claim_extractor.py first?")
        return

    if n is None or n <= 0 or n >= len(claims):
        sample = claims
    else:
        sample = stratified_sample(claims, n, balance_success_fail, seed=seed)

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for c in sample:
            gt_raw = c.get("gt_symbols_TL_TR_BL_BR", [])
            w.writerow({
                "claim_id":            c.get("claim_id", ""),
                "episode_id":          c.get("episode_id", ""),
                "baseline_name":       c.get("baseline_name", ""),
                "extracted_claim":     c.get("extracted_claim", ""),
                "gt_symbols_readable": _format_gt(gt_raw),
                "gold_label":          "",
                "annotator_notes":     "",
                "context_next":        c.get("context_next", ""),
                "image_path":          c.get("image_path", ""),
                "turn_index":          c.get("turn_index", ""),
                "episode_success":     c.get("episode_success", ""),
                "episode_final_score": c.get("episode_final_score", ""),
            })

    print(f"Exported {len(sample)} claims -> {os.path.abspath(out_csv)}")
    print()
    print("Annotation instructions:")
    print("  Focus on these two side-by-side columns:")
    print("    extracted_claim     <- what the Solver said it saw")
    print("    gt_symbols_readable <- what was actually in the image: TL:X | TR:X | BL:X | BR:X")
    print()
    print("  Fill in gold_label with one of:")
    print("    supported    - the claim is consistent with the image")
    print("    unsupported  - the claim contradicts the image, or describes symbols not present")
    print("    ambiguous    - too vague to verify, or only partially correct")
    print()
    print("  NOTE: do not look at episode_success while labelling")
    print("        to avoid confirmation bias.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--claims", default="pilot_results/claims.jsonl")
    p.add_argument("--out_csv", default="pilot_results/annotation_sheet.csv")
    p.add_argument("--n", type=int, default=150,
                   help="Number of claims to export (0 = export all).")
    p.add_argument("--balance_success_fail", action="store_true",
                   help="Stratify sample across (baseline x success/fail) buckets.")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    export(args.claims, args.out_csv,
           args.n, args.balance_success_fail, args.seed)


if __name__ == "__main__":
    main()