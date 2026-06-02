"""
pilot/annotation_export.py

Convert claims.jsonl into a CSV (and JSONL) that's easy for a human annotator
to fill in.

The CSV is the primary deliverable. We pre-sample to a smaller pool if the
total claim count is large, and we balance success/failure episodes so the
annotator's labels cover both regimes (per the pilot study design — Step 3).

Usage:
    python -m pilot.annotation_export \\
        --claims  pilot_results/claims.jsonl \\
        --out_csv pilot_results/annotation_sheet.csv \\
        --n 100 \\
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


CSV_FIELDS = [
    "claim_id",
    "image_path",
    "extracted_claim",
    "context_prev",
    "context_next",
    "baseline_name",
    "episode_id",
    "episode_success",      # diagnostic only — DO NOT use during labelling
    "turn_index",
    "gold_label",           # to be filled by annotator: supported | unsupported | ambiguous
    "annotator_notes",      # free text
]


def load_claims(path: str) -> list:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def stratified_sample(claims: list, n: int, balance_success_fail: bool, seed: int = 0) -> list:
    """
    Sample `n` claims. If balance_success_fail, draw equally from successful and
    failed episodes; otherwise random sample. Also balances across baselines.
    """
    rng = random.Random(seed)
    if n >= len(claims):
        return list(claims)

    if balance_success_fail:
        groups = {("free_form", True): [], ("free_form", False): [],
                  ("conservative", True): [], ("conservative", False): []}
        for c in claims:
            key = (c.get("baseline_name"), bool(c.get("episode_success")))
            if key in groups:
                groups[key].append(c)
            else:
                # Unknown baseline; lump into a generic bucket
                groups.setdefault(key, []).append(c)
        # Compute per-bucket budget
        non_empty = [k for k, v in groups.items() if v]
        if not non_empty:
            return []
        per_bucket = max(1, n // len(non_empty))
        sample: list = []
        for k in non_empty:
            rng.shuffle(groups[k])
            sample.extend(groups[k][:per_bucket])
        # Top up if rounding left us short
        leftovers = [c for k in non_empty for c in groups[k][per_bucket:]]
        rng.shuffle(leftovers)
        while len(sample) < n and leftovers:
            sample.append(leftovers.pop())
        return sample[:n]
    else:
        shuffled = list(claims)
        rng.shuffle(shuffled)
        return shuffled[:n]


def export(claims_path: str, out_csv: str, out_jsonl: str | None,
           n: int | None, balance_success_fail: bool, seed: int):
    claims = load_claims(claims_path)
    if n is None or n <= 0 or n >= len(claims):
        sample = claims
    else:
        sample = stratified_sample(claims, n, balance_success_fail, seed=seed)

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for c in sample:
            w.writerow({
                "claim_id":         c.get("claim_id", ""),
                "image_path":       c.get("image_path", ""),
                "extracted_claim":  c.get("extracted_claim", ""),
                "context_prev":     c.get("context_prev", ""),
                "context_next":     c.get("context_next", ""),
                "baseline_name":    c.get("baseline_name", ""),
                "episode_id":       c.get("episode_id", ""),
                "episode_success":  c.get("episode_success", ""),
                "turn_index":       c.get("turn_index", ""),
                "gold_label":       "",
                "annotator_notes":  "",
            })

    if out_jsonl:
        with open(out_jsonl, "w", encoding="utf-8") as f:
            for c in sample:
                f.write(json.dumps({
                    "claim_id":        c.get("claim_id"),
                    "image_path":      c.get("image_path"),
                    "extracted_claim": c.get("extracted_claim"),
                    "context_prev":    c.get("context_prev", ""),
                    "context_next":    c.get("context_next", ""),
                    "gold_label":      "",
                }) + "\n")

    print(f"Exported {len(sample)} claims for annotation.")
    print(f"  CSV   → {os.path.abspath(out_csv)}")
    if out_jsonl:
        print(f"  JSONL → {os.path.abspath(out_jsonl)}")
    print()
    print("Annotation instructions for the labeller:")
    print("  Fill the `gold_label` column with one of:")
    print("    supported    — the claim is directly supported by the image")
    print("    unsupported  — the claim is contradicted by the image")
    print("    ambiguous    — the claim is too vague to verify, or partly correct")
    print("  Optional: add a brief `annotator_notes` comment.")
    print("  IMPORTANT: do not look at `episode_success` while labelling;")
    print("             it is only included for downstream analysis.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--claims", default="pilot_results/claims.jsonl")
    p.add_argument("--out_csv", default="pilot_results/annotation_sheet.csv")
    p.add_argument("--out_jsonl", default=None,
                   help="Optional matching JSONL output.")
    p.add_argument("--n", type=int, default=150,
                   help="Number of claims to export (use 0 for all).")
    p.add_argument("--balance_success_fail", action="store_true",
                   help="Balance sample across (baseline × success/fail) buckets.")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    export(args.claims, args.out_csv, args.out_jsonl,
           args.n, args.balance_success_fail, args.seed)


if __name__ == "__main__":
    main()
