"""
verifiers/vlm_verifier.py

Lightweight VLM-based grounding verifier.

Interface:
    verifier = VLMVerifier(provider="openai", model="gpt-4o")
    result   = verifier.verify(image_path="...png", claim="top-left is a star")

`result` is a VerifierResult dataclass with:
    predicted_label   ∈ {"supported", "unsupported", "ambiguous"}
    confidence        ∈ [0.0, 1.0]
    raw_response      — the raw model output (for inspection/debugging)
    provider          — which backend produced it
    model             — model identifier

Providers:
    "openai"  : openai-python ≥ 1.0 + a multimodal chat model (e.g. gpt-4o)
    "mock"    : deterministic stub for offline pipeline testing

Add a new provider by writing one function `verify_<name>(...)` that returns
a VerifierResult and registering it in PROVIDERS at the bottom.

CLI:
    python -m verifiers.vlm_verifier \\
        --claims pilot_results/claims.jsonl \\
        --output pilot_results/verifier_outputs.jsonl \\
        --provider openai --model gpt-4o
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
from dataclasses import dataclass, asdict
from typing import Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


VERIFIER_SYSTEM_PROMPT = (
    "You are a strict visual grounding verifier. "
    "You will be shown an image and a single CLAIM about that image. "
    "Decide whether the claim is directly supported by what is visible in the image.\n"
    "Reply in EXACTLY this JSON format and nothing else:\n"
    '{"label": "supported" | "unsupported" | "ambiguous", '
    '"confidence": <float between 0 and 1>, '
    '"reason": "<one short sentence>"}\n'
    "Rules:\n"
    "  - 'supported'   = the claim is clearly true given the image\n"
    "  - 'unsupported' = the claim contradicts the image OR claims something not visible\n"
    "  - 'ambiguous'   = the image is too unclear, or the claim is too vague to verify\n"
    "Do not add commentary outside the JSON."
)


@dataclass
class VerifierResult:
    predicted_label: str            # "supported" | "unsupported" | "ambiguous"
    confidence: float               # 0.0..1.0
    raw_response: str
    reason: str = ""
    provider: str = ""
    model: str = ""
    error: str = ""                 # populated if the call failed


def _encode_image_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _parse_verifier_json(text: str) -> dict:
    """Try to find a JSON object in the model output, robustly."""
    # Quick path: the whole response is JSON.
    try:
        return json.loads(text.strip())
    except Exception:
        pass
    # Fallback: extract the first {...} block.
    m = re.search(r"\{.*?\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return {}


# ─────────────────────────────────────────────────────────────────────────
# Provider: OpenAI
# ─────────────────────────────────────────────────────────────────────────
def verify_openai(image_path: str, claim: str, model: str) -> VerifierResult:
    from openai import OpenAI
    client = OpenAI()
    img_b64 = _encode_image_b64(image_path)

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
            {"role": "user",
             "content": [
                 {"type": "text", "text": f'CLAIM: "{claim}"'},
                 {"type": "image_url",
                  "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
             ]},
        ],
        max_tokens=200,
    )
    text = (resp.choices[0].message.content or "").strip()
    parsed = _parse_verifier_json(text)
    label = str(parsed.get("label", "ambiguous")).lower().strip()
    if label not in {"supported", "unsupported", "ambiguous"}:
        label = "ambiguous"
    try:
        conf = float(parsed.get("confidence", 0.5))
    except (TypeError, ValueError):
        conf = 0.5
    conf = max(0.0, min(1.0, conf))
    return VerifierResult(
        predicted_label=label,
        confidence=conf,
        raw_response=text,
        reason=str(parsed.get("reason", "")),
        provider="openai",
        model=model,
    )


# ─────────────────────────────────────────────────────────────────────────
# Provider: Mock (deterministic, for offline testing)
# ─────────────────────────────────────────────────────────────────────────
def verify_mock(image_path: str, claim: str, model: str) -> VerifierResult:
    # Deterministic toy heuristic: if the claim mentions a symbol that doesn't
    # look like a single visible Unicode char, mark unsupported; else supported.
    import hashlib
    h = int(hashlib.md5(claim.encode("utf-8")).hexdigest(), 16)
    label_idx = h % 3
    label = ["supported", "unsupported", "ambiguous"][label_idx]
    conf = 0.5 + ((h >> 8) % 100) / 200.0   # 0.5..1.0
    return VerifierResult(
        predicted_label=label,
        confidence=round(conf, 3),
        raw_response=f"[mock] label={label} conf={conf:.2f}",
        reason="mock heuristic",
        provider="mock",
        model=model,
    )


PROVIDERS = {
    "openai": verify_openai,
    "mock":   verify_mock,
}


# ─────────────────────────────────────────────────────────────────────────
# High-level class
# ─────────────────────────────────────────────────────────────────────────

class VLMVerifier:
    def __init__(self, provider: str = "openai", model: str = "gpt-4o",
                 retries: int = 2, retry_sleep: float = 2.0):
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown provider '{provider}'. "
                             f"Available: {list(PROVIDERS.keys())}")
        self.provider = provider
        self.model = model
        self.retries = retries
        self.retry_sleep = retry_sleep

    def verify(self, image_path: str, claim: str) -> VerifierResult:
        if not image_path or not os.path.exists(image_path):
            return VerifierResult(
                predicted_label="ambiguous", confidence=0.0,
                raw_response="", reason="image_path missing or not found",
                provider=self.provider, model=self.model,
                error=f"image not found: {image_path}",
            )
        fn = PROVIDERS[self.provider]
        last_exc: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            try:
                return fn(image_path=image_path, claim=claim, model=self.model)
            except Exception as exc:
                last_exc = exc
                if attempt < self.retries:
                    time.sleep(self.retry_sleep)
                    continue
        return VerifierResult(
            predicted_label="ambiguous", confidence=0.0,
            raw_response="", reason="verifier call failed",
            provider=self.provider, model=self.model,
            error=str(last_exc),
        )


# ─────────────────────────────────────────────────────────────────────────
# CLI: batch over claims.jsonl
# ─────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--claims", default="pilot_results/claims.jsonl",
                   help="Input claims.jsonl")
    p.add_argument("--output", default="pilot_results/verifier_outputs.jsonl",
                   help="Output JSONL — one record per claim with verifier prediction.")
    p.add_argument("--provider", default="openai",
                   choices=list(PROVIDERS.keys()))
    p.add_argument("--model", default="gpt-4o")
    p.add_argument("--limit", type=int, default=0,
                   help="Optional cap on number of claims to verify (0 = all).")
    args = p.parse_args()

    verifier = VLMVerifier(provider=args.provider, model=args.model)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)

    n = 0
    n_errors = 0
    with open(args.claims) as f_in, open(args.output, "w") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            claim = json.loads(line)
            if args.limit and n >= args.limit:
                break
            res = verifier.verify(
                image_path=claim.get("image_path", ""),
                claim=claim.get("extracted_claim", ""),
            )
            record = {
                "claim_id":         claim.get("claim_id"),
                "image_path":       claim.get("image_path"),
                "extracted_claim":  claim.get("extracted_claim"),
                "verifier_label":   res.predicted_label,
                "verifier_confidence": res.confidence,
                "verifier_reason":  res.reason,
                "verifier_raw":     res.raw_response,
                "verifier_provider": res.provider,
                "verifier_model":   res.model,
                "verifier_error":   res.error,
            }
            f_out.write(json.dumps(record) + "\n")
            f_out.flush()
            n += 1
            if res.error:
                n_errors += 1
            if n % 25 == 0:
                print(f"  verified {n} claims ({n_errors} errors)", flush=True)

    print(f"\nVerified {n} claims, {n_errors} errors.")
    print(f"  Output → {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
