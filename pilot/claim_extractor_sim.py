"""
simplified

pilot/claim_extractor_sim.py

Extract candidate visual observation claims from saved pilot episodes.

Pipeline:
  1. Read all_episodes.jsonl produced by run_pilot_headless.py
  2. Iterate solver→expert COMMUNICATION turns (not action turns)
  3. Split solver messages into sentences (stdlib regex by default;
     spaCy is auto-used if installed)
  4. Keep sentences that look like visual observations
  5. Write claims.jsonl — one line per claim record

This is a heuristic-only pilot extractor. After you see the data you can
tighten the regex or drop in a more sophisticated extractor at the same
interface (one function: `extract_claims_from_episode`).

Usage:
    python -m pilot.claim_extractor \\
        --episodes pilot_results/all_episodes.jsonl \\
        --output   pilot_results/claims.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


# ─────────────────────────────────────────────────────────────────────────
# Sentence splitter
# ─────────────────────────────────────────────────────────────────────────

def _split_sentences_regex(text: str) -> list:
    """Lightweight stdlib regex splitter."""
    text = re.sub(r"\s+", " ", text.strip())
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"\(\[])", text)
    return [p.strip() for p in parts if len(p.strip()) > 0]


def _split_sentences_spacy(text: str) -> list:
    nlp = _split_sentences_spacy._nlp
    return [s.text.strip() for s in nlp(text).sents if s.text.strip()]


def _get_splitter():
    """Return spaCy-based splitter if available, else regex."""
    try:
        import spacy
        try:
            nlp = spacy.load("en_core_web_sm", disable=["ner", "tagger"])
        except OSError:
            # spaCy installed but model not downloaded; fall back to blank
            nlp = spacy.blank("en")
            nlp.add_pipe("sentencizer")
        _split_sentences_spacy._nlp = nlp
        return _split_sentences_spacy
    except Exception:
        return _split_sentences_regex


# ─────────────────────────────────────────────────────────────────────────
# Observational filter
# ─────────────────────────────────────────────────────────────────────────

# Words / phrases that indicate the sentence is making a visual claim.
_VISION_WORDS = re.compile(
    r"\b("
    r"see|sees|seen|seeing|"
    r"shows?|showing|"
    r"appears?|appearing|"
    r"looks?(\s+like)?|looking|"
    r"notice|notices|observed?|observing|"
    r"visible|displayed|display(s|ing)?|"
    r"there\s+(is|are)|I\s+can\s+see|I\s+see|I\s+notice|"
    r"top.?left|top.?right|bottom.?left|bottom.?right|"
    r"upper|lower|leftmost|rightmost|"
    r"left|right|center|middle|corner|position|"
    r"symbol|character|glyph|image|picture|icon|letter|"
    r"number|digit|color|colour|shape|"
    r"button|grid|square|cell|tile|row|column"
    r")\b",
    re.IGNORECASE,
)

# Sentences that are NOT visual observations (questions / plans / reasoning).
_NON_OBS_OPENERS = re.compile(
    r"^("
    r"What|Which|Where|How|Why|"
    r"Can\s+you|Could\s+you|Would\s+you|Should\s+I|"
    r"Please|"
    r"I\s+(need|should|will|believe|think|want|am\s+going|am\s+not\s+sure)|"
    r"Let\s+me|Let's|Let\s+us|We\s+(should|need|must)|"
    r"According\s+to|Based\s+on|"
    r"The\s+manual|The\s+instructions|"
    r"Thank|Thanks|Great|Sure|Okay|OK|Got\s+it|Understood|"
    r"I'?ll\s+press|I\s+will\s+press"
    r")\b",
    re.IGNORECASE,
)

_MIN_WORDS = 4


def is_observational(sentence: str) -> bool:
    """Heuristic: True if `sentence` looks like a visual observation claim."""
    words = sentence.split()
    if len(words) < _MIN_WORDS:
        return False
    if _NON_OBS_OPENERS.match(sentence):
        return False
    return bool(_VISION_WORDS.search(sentence))


# ─────────────────────────────────────────────────────────────────────────
# Extractor
# ─────────────────────────────────────────────────────────────────────────

def _find_latest_image_path(conversation: list, upto_index: int) -> str:
    """Walk backwards to find the most recent solver image_path."""
    for i in range(upto_index, -1, -1):
        ent = conversation[i]
        if ent.get("from") == "SOLVER" and ent.get("image_path"):
            return ent["image_path"]
    return ""


def extract_claims_from_episode(episode: dict, splitter=None) -> list:
    if splitter is None:
        splitter = _get_splitter()

    claims: list = []
    conversation = episode.get("conversation", [])
    episode_id = episode.get("episode_id", "unknown")

    for i, entry in enumerate(conversation):
        if entry.get("from") != "SOLVER":
            continue
        if not entry.get("is_communication", False):
            continue  # action turn — not a claim

        message = (entry.get("value") or "").strip()
        if not message:
            continue

        image_path = entry.get("image_path") or _find_latest_image_path(conversation, i)

        # ±1 turn context
        prev_entry = conversation[i - 1] if i > 0 else None
        next_entry = conversation[i + 1] if i + 1 < len(conversation) else None

        sentences = splitter(message)
        for sent_idx, sent in enumerate(sentences):
            if not is_observational(sent):
                continue
            claim_id = (f"{episode_id}_t{entry.get('turn', i):02d}"
                        f"_s{sent_idx:02d}")
            gt_symbols = (episode.get("puzzle_metadata", {})
                                 .get("grid_symbols_TL_TR_BL_BR", []))
            claims.append({
                # -- identifier --
                "claim_id":      claim_id,
                "episode_id":    episode_id,
                "baseline_name": episode.get("baseline_name"),
                "seed":          episode.get("seed"),
                # -- core: compare these three to judge visual grounding --
                "extracted_claim":        sent,
                "gt_symbols_TL_TR_BL_BR": gt_symbols,
                "image_path":             image_path,
                # turn_index: which turn this claim came from (matches images/turn_NN.png)
                # usually 0 for KeyPad, but can be 2, 4, etc. if Solver re-describes after a mistake
                "turn_index": entry.get("turn", i),
                # -- outcome: used when analysing grounding vs success/failure --
                "episode_success":     episode.get("success", False),
                "episode_final_score": episode.get("final_score", 0.0),
                # -- context: Expert reply, helps understand the claim during annotation --
                "context_next": (next_entry.get("value", "") if next_entry else ""),
                # -- fill in during annotation: supported | unsupported | ambiguous --
                "gold_label": "",
            })

    return claims


def extract_all(episodes_jsonl: str, output_path: str):
    if not os.path.exists(episodes_jsonl):
        raise FileNotFoundError(f"Episodes file not found: {episodes_jsonl}")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)

    splitter = _get_splitter()
    counts = {"episodes": 0, "claims": 0, "by_baseline": {}, "by_outcome": {"success": 0, "fail": 0}}

    with open(output_path, "w") as out_f, open(episodes_jsonl) as in_f:
        for line in in_f:
            line = line.strip()
            if not line:
                continue
            episode = json.loads(line)
            claims = extract_claims_from_episode(episode, splitter=splitter)
            for c in claims:
                out_f.write(json.dumps(c) + "\n")
            counts["episodes"] += 1
            counts["claims"] += len(claims)
            bl = episode.get("baseline_name", "unknown")
            counts["by_baseline"][bl] = counts["by_baseline"].get(bl, 0) + len(claims)
            counts["by_outcome"]["success" if episode.get("success") else "fail"] += len(claims)

    print(f"\nClaim extraction complete.")
    print(f"  Episodes processed : {counts['episodes']}")
    print(f"  Total claims       : {counts['claims']}")
    print(f"  By baseline        :")
    for bl, n in counts["by_baseline"].items():
        print(f"    {bl:<24} {n}")
    print(f"  By episode outcome :")
    for k, n in counts["by_outcome"].items():
        print(f"    {k:<24} {n}")
    print(f"  Output → {os.path.abspath(output_path)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", default="pilot_results/all_episodes.jsonl")
    p.add_argument("--output", default=None,
                   help="claims.jsonl path (default: alongside --episodes)")
    args = p.parse_args()
    if args.output is None:
        args.output = os.path.join(os.path.dirname(os.path.abspath(args.episodes)),
                                   "claims.jsonl")
    extract_all(args.episodes, args.output)


if __name__ == "__main__":
    main()