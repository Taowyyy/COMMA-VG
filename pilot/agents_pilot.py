"""
pilot/agents_pilot.py

Lightweight Solver and Expert agents for the pilot study.

Design choice (explained in the README): the original COMMA agents (e.g.
`agents/gpt4o_agent.py`) inherit from a Tk-aware base and rely on
`solver.capture_screen_area(...)` which screenshots the Tkinter window.
For a headless Discovery run, the cleanest path is a small, purpose-built
agent layer that takes an image *file path* directly. The conversation log
format stays identical to COMMA's `{"from": "SOLVER"/"EXPERT", "value": ...}`
so downstream tools (claim extractor, judge.py, summarize_results.py) keep
working without modification.

Two providers ship out of the box:
  - "openai" : openai-python >= 1.0 with a multimodal chat model (gpt-4o, ...)
  - "mock"   : deterministic stub used for offline smoke tests / CI

To add a new provider (Azure, Anthropic, local VLM, ...): write a small
`build_client(model_name)` and `call_vlm(...)` adapter and register it in
PROVIDERS at the bottom of this file.
"""

from __future__ import annotations

import base64
import os
import random
import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────
# Conversation message format — matches COMMA's existing convention
#   {"from": "SOLVER"|"EXPERT"|"ENVIRONMENT", "value": "<text>"}
# We add a few extra fields for the pilot (turn, image_path, is_communication,
# is_mistake) without breaking that contract.
# ─────────────────────────────────────────────────────────────────────────


def _encode_image_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# ─────────────────────────────────────────────────────────────────────────
# Provider adapters
# ─────────────────────────────────────────────────────────────────────────

def _openai_chat(
    *,
    model: str,
    system_prompt: str,
    messages: list,
    image_path: Optional[str],
) -> Tuple[str, dict]:
    """
    Call an OpenAI multimodal chat model. Returns (text, token_usage_dict).
    Requires:
        pip install openai
        export OPENAI_API_KEY=...
    """
    from openai import OpenAI   # imported lazily
    client = OpenAI()           # picks up OPENAI_API_KEY from env

    chat = [{"role": "system", "content": system_prompt}]
    for m in messages:
        # OpenAI roles are "user" / "assistant"; we map COMMA roles accordingly
        # from the agent's perspective: this agent's own past turns -> assistant,
        # everyone else's turns -> user. The caller (Solver/ExpertAgent) handles
        # that mapping before invoking this function.
        chat.append(m)

    # If we have an image, attach it to the LAST user message.
    if image_path and os.path.exists(image_path):
        # Find the last user message and convert its content to multimodal form
        for i in range(len(chat) - 1, -1, -1):
            if chat[i]["role"] == "user":
                img_b64 = _encode_image_b64(image_path)
                chat[i] = {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": chat[i]["content"]},
                        {"type": "image_url",
                         "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                    ],
                }
                break

    resp = client.chat.completions.create(model=model, messages=chat, max_tokens=512)
    text = resp.choices[0].message.content or ""
    usage = {}
    if getattr(resp, "usage", None) is not None:
        usage = {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "total_tokens": resp.usage.total_tokens,
        }
    return text, usage


def _mock_chat(
    *,
    model: str,
    system_prompt: str,
    messages: list,
    image_path: Optional[str],
) -> Tuple[str, dict]:
    """
    Deterministic stub. Generates a plausible solver/expert exchange so the
    entire pipeline (logging → claim extraction → analysis) can be tested
    offline without an API key.

    The behaviour key off of `system_prompt` content:
      - if "SOLVER" appears → produce a fake visual claim or an action
      - if "EXPERT" appears → instruct the solver to press 4 buttons
    """
    # Seed RNG from message history to keep mock outputs reproducible per turn.
    rng = random.Random(hash((system_prompt[:40], len(messages))) & 0xFFFFFFFF)

    # Role detection: look at the FIRST identifying phrase. Both prompts contain
    # the strings "SOLVER" and "EXPERT" elsewhere (the manual mentions both),
    # so we anchor on "You are the SOLVER" / "You are the EXPERT".
    is_solver = "You are the SOLVER" in system_prompt
    n_prev_assistant = sum(1 for m in messages if m["role"] == "assistant")

    if is_solver:
        # First solver turn: emit a fake visual description.
        # Later solver turns: emit the 4 button presses in sequence.
        if n_prev_assistant == 0:
            fake_syms = rng.sample(["@", "#", "$", "%", "&", "?", "A", "B", "C"], 4)
            descriptions = [
                f"I can see four symbols in a 2x2 grid. Top-left appears to be {fake_syms[0]}, top-right is {fake_syms[1]}, bottom-left looks like {fake_syms[2]}, and bottom-right is {fake_syms[3]}.",
                f"The image shows a 2x2 keypad. I see {fake_syms[0]} in the top-left and {fake_syms[1]} in the top-right. I think I see {fake_syms[2]} on the bottom-left, though the symbol is a bit unclear.",
                f"There is a grid with four characters: {fake_syms[0]}, {fake_syms[1]}, {fake_syms[2]}, {fake_syms[3]}. Can you tell me the correct order to press?",
            ]
            return rng.choice(descriptions), {"prompt_tokens": 80, "completion_tokens": 40, "total_tokens": 120}
        else:
            actions = [
                "press_top_left_button",
                "press_top_right_button",
                "press_bottom_left_button",
                "press_bottom_right_button",
            ]
            rng.shuffle(actions)
            return "\n".join(actions), {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
    else:
        # Expert: tell solver to press the four buttons in some order.
        order = [
            "press_top_left_button",
            "press_top_right_button",
            "press_bottom_left_button",
            "press_bottom_right_button",
        ]
        rng.shuffle(order)
        text = "Press the buttons in this order:\n" + "\n".join(order)
        return text, {"prompt_tokens": 90, "completion_tokens": 30, "total_tokens": 120}


PROVIDERS = {
    "openai": _openai_chat,
    "mock":   _mock_chat,
}


# ─────────────────────────────────────────────────────────────────────────
# Agent classes — preserve COMMA's interface (role, conversation, respond, clear)
# ─────────────────────────────────────────────────────────────────────────

@dataclass
class PilotAgent:
    """Shared base for both solver and expert."""
    role: str                       # "SOLVER" | "EXPERT"
    model: str                      # e.g. "gpt-4o"
    system_prompt: str
    provider: str = "openai"
    conversation: list = field(default_factory=list)   # COMMA-style {"from", "value"} log
    token_usage: dict = field(default_factory=lambda: {"prompt_tokens": 0,
                                                        "completion_tokens": 0,
                                                        "total_tokens": 0})

    def clear(self):
        self.conversation = []
        self.token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def _build_chat_history(self) -> list:
        """Map COMMA-style log → OpenAI chat-style (user/assistant) messages."""
        chat = []
        for m in self.conversation:
            speaker = m.get("from", "").upper()
            text = m.get("value", "")
            if speaker == self.role:
                chat.append({"role": "assistant", "content": text})
            else:
                # Prefix the speaker so the model knows who said what.
                chat.append({"role": "user", "content": f"[{speaker}] {text}"})
        return chat

    def _call(self, image_path: Optional[str]) -> Tuple[str, dict]:
        fn: Callable = PROVIDERS[self.provider]
        text, usage = fn(
            model=self.model,
            system_prompt=self.system_prompt,
            messages=self._build_chat_history(),
            image_path=image_path,
        )
        # Accumulate token usage
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            self.token_usage[k] = self.token_usage.get(k, 0) + usage.get(k, 0)
        return text, usage


class SolverAgent(PilotAgent):
    """Sees the puzzle image; outputs either a description or action(s)."""

    def respond(self, image_path: Optional[str], actions: List[str]) -> str:
        # We pass actions implicitly through the system prompt; if the caller
        # wants to surface them explicitly, they can append a brief reminder
        # to the conversation before calling respond().
        text, _ = self._call(image_path=image_path)
        return text


class ExpertAgent(PilotAgent):
    """Sees the manual (injected via system_prompt) but not the image."""

    def respond(self, image_path: Optional[str] = None, actions: Optional[list] = None) -> str:
        # Expert never sees the image — drop it.
        text, _ = self._call(image_path=None)
        return text


# ─────────────────────────────────────────────────────────────────────────
# Action parsing — pulls action names out of a solver message
# ─────────────────────────────────────────────────────────────────────────

def parse_actions_from_message(message: str, valid_actions: List[str]) -> List[str]:
    """
    Extract valid action names that appear in `message`, preserving order.
    Matches COMMA's "exact string matching" convention from the paper §4.1.
    Returns [] if the message looks like a communication turn (no action keyword).
    """
    found: List[Tuple[int, str]] = []
    for action in valid_actions:
        for m in re.finditer(re.escape(action), message):
            found.append((m.start(), action))
    found.sort()
    return [a for _, a in found]
