"""
pilot/analyze_pilot_results.py

Compute the core pilot study results from:
    pilot_results/all_episodes.jsonl       (run_pilot_headless.py)
    pilot_results/claims.jsonl             (claim_extractor.py)
    pilot_results/annotation_sheet.csv     (human labels, optional)
    pilot_results/verifier_outputs.jsonl   (vlm_verifier.py, optional)

Produces (under --analysis_dir):
    result_A_claim_existence.csv             # unsupported-claim ratio per baseline
    result_B_success_vs_failure.csv          # unsupported ratio | success / fail
    result_C_success_with_unsupported.csv    # qualitative examples (CSV + JSONL)
    result_D_verifier_vs_human.csv           # agreement metrics
    summary.json                             # all numbers in one place
    plot_*.png                               # simple matplotlib figures (if available)

Usage:
    python -m pilot.analyze_pilot_results --results_dir pilot_results
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from typing import Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


# ─────────────────────────────────────────────────────────────────────────
# Loaders
# ─────────────────────────────────────────────────────────────────────────

def _load_jsonl(path: str) -> list:
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _load_annotations_csv(path: str) -> dict:
    """Map claim_id -> {gold_label, annotator_notes}."""
    out: dict = {}
    if not os.path.exists(path):
        return out
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label = (row.get("gold_label") or "").strip().lower()
            if label:
                out[row["claim_id"]] = {
                    "gold_label": label,
                    "annotator_notes": row.get("annotator_notes", ""),
                }
    return out


# ─────────────────────────────────────────────────────────────────────────
# Result builders
# ─────────────────────────────────────────────────────────────────────────

def _label_for(claim_id: str, annotations: dict, verifier_by_id: dict,
               source: str) -> Optional[str]:
    """Get a unified label string for a claim.

    source ∈ {"human", "verifier"}. Returns one of:
        "supported" | "unsupported" | "ambiguous" | None (missing)
    """
    if source == "human":
        ent = annotations.get(claim_id)
        if not ent:
            return None
        v = ent["gold_label"].lower().strip()
        if v.startswith("support"):
            return "supported"
        if v.startswith("unsupport"):
            return "unsupported"
        if v.startswith("ambig"):
            return "ambiguous"
        return None
    if source == "verifier":
        ent = verifier_by_id.get(claim_id)
        if not ent:
            return None
        return ent.get("verifier_label")
    return None


def result_A(claims: list, annotations: dict, verifier_by_id: dict, source: str):
    """
    Result A: prevalence of unsupported claims.
      - per-baseline unsupported / total claims (ignoring ambiguous)
      - per-baseline fraction of episodes containing ≥1 unsupported claim
    """
    by_baseline = defaultdict(lambda: {"total": 0, "supported": 0, "unsupported": 0,
                                        "ambiguous": 0, "episodes_with_unsupported": set(),
                                        "all_episodes": set()})
    for c in claims:
        bl = c.get("baseline_name", "unknown")
        ep = c.get("episode_id")
        lbl = _label_for(c["claim_id"], annotations, verifier_by_id, source)
        by_baseline[bl]["all_episodes"].add(ep)
        by_baseline[bl]["total"] += 1
        if lbl == "supported":
            by_baseline[bl]["supported"] += 1
        elif lbl == "unsupported":
            by_baseline[bl]["unsupported"] += 1
            by_baseline[bl]["episodes_with_unsupported"].add(ep)
        elif lbl == "ambiguous":
            by_baseline[bl]["ambiguous"] += 1
        # else: no label — skipped

    rows = []
    for bl, d in by_baseline.items():
        labelled = d["supported"] + d["unsupported"]
        unsup_ratio = (d["unsupported"] / labelled) if labelled else 0.0
        n_eps = len(d["all_episodes"]) or 1
        ep_with_unsup_frac = len(d["episodes_with_unsupported"]) / n_eps
        rows.append({
            "baseline": bl,
            "source": source,
            "total_claims": d["total"],
            "supported": d["supported"],
            "unsupported": d["unsupported"],
            "ambiguous": d["ambiguous"],
            "labelled_supported_unsupported": labelled,
            "unsupported_ratio": round(unsup_ratio, 4),
            "n_episodes": n_eps,
            "episodes_with_unsupported": len(d["episodes_with_unsupported"]),
            "episodes_with_unsupported_fraction": round(ep_with_unsup_frac, 4),
        })
    return rows


def result_B(claims: list, annotations: dict, verifier_by_id: dict, source: str):
    """
    Result B: unsupported ratio in successful vs failed episodes (per baseline).
    """
    by_key = defaultdict(lambda: {"supported": 0, "unsupported": 0, "ambiguous": 0})
    for c in claims:
        lbl = _label_for(c["claim_id"], annotations, verifier_by_id, source)
        if lbl is None:
            continue
        key = (c.get("baseline_name", "unknown"),
               "success" if c.get("episode_success") else "failure")
        by_key[key][lbl] = by_key[key].get(lbl, 0) + 1

    rows = []
    for (bl, outcome), d in by_key.items():
        denom = d["supported"] + d["unsupported"]
        rows.append({
            "baseline": bl,
            "outcome": outcome,
            "source": source,
            "supported": d["supported"],
            "unsupported": d["unsupported"],
            "ambiguous": d["ambiguous"],
            "unsupported_ratio": round(d["unsupported"] / denom, 4) if denom else 0.0,
        })
    return rows


def result_C(claims: list, annotations: dict, verifier_by_id: dict, source: str,
             k: int = 10):
    """
    Result C: qualitative examples — successful episodes that still contain
    at least one unsupported claim. Returns up to `k` examples.
    """
    eps_with_unsup = defaultdict(list)
    for c in claims:
        lbl = _label_for(c["claim_id"], annotations, verifier_by_id, source)
        if lbl == "unsupported" and c.get("episode_success"):
            eps_with_unsup[c["episode_id"]].append(c)
    examples = []
    for ep_id, cs in list(eps_with_unsup.items())[:k]:
        for c in cs[:3]:  # at most 3 example claims per episode
            examples.append({
                "episode_id": ep_id,
                "baseline_name": c.get("baseline_name"),
                "image_path": c.get("image_path"),
                "extracted_claim": c.get("extracted_claim"),
                "context_prev": c.get("context_prev", ""),
                "context_next": c.get("context_next", ""),
                "source": source,
            })
    return examples


def result_D(claims: list, annotations: dict, verifier_by_id: dict):
    """
    Result D: verifier–human agreement on the same claims.
    Returns (rows, summary_dict).
    """
    # Confusion: rows are human labels, cols are verifier labels.
    labels = ["supported", "unsupported", "ambiguous"]
    cm = {h: {v: 0 for v in labels} for h in labels}
    matches = 0
    n = 0
    # Binary-mode counts (ignore ambiguous)
    bin_tp = bin_tn = bin_fp = bin_fn = 0

    for c in claims:
        cid = c["claim_id"]
        h = _label_for(cid, annotations, verifier_by_id, "human")
        v = _label_for(cid, annotations, verifier_by_id, "verifier")
        if h is None or v is None:
            continue
        cm[h][v] += 1
        n += 1
        if h == v:
            matches += 1
        if h in ("supported", "unsupported") and v in ("supported", "unsupported"):
            # Define "positive" = unsupported (the thing we want to flag)
            if h == "unsupported" and v == "unsupported":
                bin_tp += 1
            elif h == "supported" and v == "supported":
                bin_tn += 1
            elif h == "supported" and v == "unsupported":
                bin_fp += 1
            elif h == "unsupported" and v == "supported":
                bin_fn += 1

    accuracy = matches / n if n else 0.0
    precision = bin_tp / (bin_tp + bin_fp) if (bin_tp + bin_fp) else 0.0
    recall    = bin_tp / (bin_tp + bin_fn) if (bin_tp + bin_fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    rows = []
    for h in labels:
        for v in labels:
            rows.append({"human_label": h, "verifier_label": v, "count": cm[h][v]})

    summary = {
        "n_paired_claims": n,
        "overall_3way_accuracy": round(accuracy, 4),
        "binary_target": "unsupported",
        "binary_precision": round(precision, 4),
        "binary_recall": round(recall, 4),
        "binary_f1": round(f1, 4),
    }
    return rows, summary


# ─────────────────────────────────────────────────────────────────────────
# Plots (optional — degrade gracefully if matplotlib missing)
# ─────────────────────────────────────────────────────────────────────────

def _maybe_plot_unsup_by_outcome(rows_B: list, out_path: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    baselines = sorted({r["baseline"] for r in rows_B})
    success_vals = {r["baseline"]: r["unsupported_ratio"]
                    for r in rows_B if r["outcome"] == "success"}
    fail_vals    = {r["baseline"]: r["unsupported_ratio"]
                    for r in rows_B if r["outcome"] == "failure"}

    x = list(range(len(baselines)))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i - w/2 for i in x], [success_vals.get(b, 0) for b in baselines],
           width=w, label="success episodes")
    ax.bar([i + w/2 for i in x], [fail_vals.get(b, 0) for b in baselines],
           width=w, label="failure episodes")
    ax.set_xticks(x)
    ax.set_xticklabels(baselines)
    ax.set_ylabel("unsupported claim ratio")
    ax.set_title("Result B: unsupported ratio, success vs failure")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)
    return True


# ─────────────────────────────────────────────────────────────────────────
# Driver
# ─────────────────────────────────────────────────────────────────────────

def _write_csv(rows: list, path: str):
    if not rows:
        # write empty file with no headers — keeps downstream tools happy
        open(path, "w").close()
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def analyze(results_dir: str, analysis_dir: str | None = None):
    episodes_path = os.path.join(results_dir, "all_episodes.jsonl")
    claims_path = os.path.join(results_dir, "claims.jsonl")
    annot_path = os.path.join(results_dir, "annotation_sheet.csv")
    verifier_path = os.path.join(results_dir, "verifier_outputs.jsonl")

    analysis_dir = analysis_dir or os.path.join(results_dir, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)

    episodes = _load_jsonl(episodes_path)
    claims = _load_jsonl(claims_path)
    annotations = _load_annotations_csv(annot_path)
    verifier = _load_jsonl(verifier_path)
    verifier_by_id = {v["claim_id"]: v for v in verifier if "claim_id" in v}

    print(f"Loaded:")
    print(f"  episodes      : {len(episodes)}")
    print(f"  claims        : {len(claims)}")
    print(f"  human labels  : {len(annotations)}")
    print(f"  verifier rows : {len(verifier)}")

    summary: dict = {
        "n_episodes": len(episodes),
        "n_claims": len(claims),
        "n_human_labels": len(annotations),
        "n_verifier_labels": len(verifier),
    }

    # Choose which source(s) to analyze. If we have both, run both side-by-side.
    sources = []
    if annotations:
        sources.append("human")
    if verifier_by_id:
        sources.append("verifier")
    if not sources:
        print("\nWARN: neither human annotations nor verifier outputs found. "
              "Analysis will be empty — run annotation_export.py and/or "
              "verifiers.vlm_verifier first.")
        sources = ["verifier"]   # still write empty tables for consistency

    # Result A
    rows_A = []
    for src in sources:
        rows_A.extend(result_A(claims, annotations, verifier_by_id, src))
    _write_csv(rows_A, os.path.join(analysis_dir, "result_A_claim_existence.csv"))
    summary["result_A"] = rows_A

    # Result B
    rows_B = []
    for src in sources:
        rows_B.extend(result_B(claims, annotations, verifier_by_id, src))
    _write_csv(rows_B, os.path.join(analysis_dir, "result_B_success_vs_failure.csv"))
    summary["result_B"] = rows_B

    # Result C — qualitative examples
    rows_C = []
    for src in sources:
        rows_C.extend(result_C(claims, annotations, verifier_by_id, src))
    _write_csv(rows_C, os.path.join(analysis_dir, "result_C_success_with_unsupported.csv"))
    with open(os.path.join(analysis_dir, "result_C_success_with_unsupported.jsonl"), "w") as f:
        for r in rows_C:
            f.write(json.dumps(r) + "\n")
    summary["result_C_count"] = len(rows_C)

    # Result D — verifier vs human (only if we have both)
    if annotations and verifier_by_id:
        rows_D, summary_D = result_D(claims, annotations, verifier_by_id)
        _write_csv(rows_D, os.path.join(analysis_dir, "result_D_verifier_vs_human.csv"))
        summary["result_D"] = summary_D
    else:
        summary["result_D"] = "skipped — need both annotations and verifier outputs"

    # Plot
    plot_path = os.path.join(analysis_dir, "plot_unsupported_by_outcome.png")
    plotted = _maybe_plot_unsup_by_outcome(rows_B, plot_path)
    summary["plot_generated"] = bool(plotted)

    with open(os.path.join(analysis_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Console report
    print("\n" + "=" * 64)
    print("  ANALYSIS COMPLETE")
    print("=" * 64)
    print(f"  Files written under: {os.path.abspath(analysis_dir)}/")
    print(f"    result_A_claim_existence.csv")
    print(f"    result_B_success_vs_failure.csv")
    print(f"    result_C_success_with_unsupported.csv (+ .jsonl)")
    if annotations and verifier_by_id:
        print(f"    result_D_verifier_vs_human.csv")
    if plotted:
        print(f"    plot_unsupported_by_outcome.png")
    print(f"    summary.json")

    # Quick console summary of result A
    if rows_A:
        print("\n  Quick view — Result A (unsupported claim ratio):")
        for r in rows_A:
            print(f"    {r['baseline']:<18} [{r['source']:<8}] "
                  f"unsup_ratio={r['unsupported_ratio']:.3f}  "
                  f"({r['unsupported']}/{r['labelled_supported_unsupported']})  "
                  f"eps_with_unsup_frac={r['episodes_with_unsupported_fraction']:.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="pilot_results")
    p.add_argument("--analysis_dir", default=None,
                   help="Output dir (default: <results_dir>/analysis)")
    args = p.parse_args()
    analyze(args.results_dir, args.analysis_dir)


if __name__ == "__main__":
    main()
