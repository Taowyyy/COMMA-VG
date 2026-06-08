"""
pilot/agents_pilot.py  ── v2 (CORRECTED to match original COMMA agent.py exactly)
===================================================================================

DIFFERENCES FROM v1 (all three were causing failures):

  v1 WRONG  → v2 CORRECT
  ─────────────────────────────────────────────────────────────────────────────
  [SOLVER]: text   →  SOLVER: text         (no brackets — matches COMMA)
  \n between turns →  \n\n between turns    (double newline — matches COMMA)
  "Actions: a,b"   →  Full COMMA format     ("The available actions are:\n...")
   (inside prompt)      (prepended BEFORE prompt)
  [SOLVER]:        →  SOLVER:               (final marker, no brackets)

How to verify: the prompt produced by _build_prompt_text() for the solver
should look EXACTLY like:

  The available actions are:
  press_top_left_button
  press_top_right_button
  press_bottom_left_button
  press_bottom_right_button

  When you want to perform an action, follow this format:
  action_name


  You are the solver in a cooperative game...ONLY FINISH THE SOLVER'S DIALOGUE.

  SOLVER: I see a 2×2 grid...

  EXPERT: Press the buttons in order...

  SOLVER: 

This matches get_conversation_history_string() in the original COMMA agent.py
(concatenated format, model="qwenVL" branch) exactly.

Interface for run_pilot_headless.py — UNCHANGED:
  SolverAgent(role, model, system_prompt, provider)
  ExpertAgent(role, model, system_prompt, provider)
  agent.conversation    list[{"from": str, "value": str}]
  agent.token_usage     dict
  agent.clear()
  solver.respond(image_path, actions) → str
  expert.respond()                    → str
  parse_actions_from_message(msg, valid_actions) → list[str]
"""

from __future__ import annotations

import base64
import os
import random
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union

# ─────────────────────────────────────────────────────────────────────────
# HuggingFace model cache — loaded once per process
# ─────────────────────────────────────────────────────────────────────────
_HF_CACHE: dict = {}   # model_name → (model, processor, device)


# def _load_qwen2vl(model_name: str):
#     """
#     Load Qwen2-VL / Qwen2.5-VL. Matches qwenVL2.py exactly:
#       torch_dtype="auto", max_pixels=256*28*28, .to(device)
#     """
#     import torch
#     if not hasattr(torch.compiler, "is_compiling"):
#         torch.compiler.is_compiling = lambda: False

#     from transformers import AutoProcessor
#     # if "Qwen2.5-VL" in model_name:
#     #     from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls
#     # else:
#     #     from transformers import Qwen2VLForConditionalGeneration as ModelCls

#     if "Qwen3-VL" in model_name:
#         from transformers import Qwen3VLMoeForConditionalGeneration as ModelCls
#     elif "Qwen2.5-VL" in model_name:
#         from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls
#     else:
#         from transformers import Qwen2VLForConditionalGeneration as ModelCls

#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     model = ModelCls.from_pretrained(model_name, torch_dtype="auto").to(device)
#     processor = AutoProcessor.from_pretrained(
#         model_name, max_pixels=256 * 28 * 28,
#     )
#     return model, processor, device

def _load_qwen2vl(model_name: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",          # ← 改用 device_map="auto"，大模型自动分配
    )
    processor = AutoProcessor.from_pretrained(
        model_name, max_pixels=256 * 28 * 28,
    )
    device = next(model.parameters()).device
    return model, processor, device


# ─────────────────────────────────────────────────────────────────────────
# Provider functions
# ─────────────────────────────────────────────────────────────────────────

def _huggingface_chat(
    *, model: str, prompt_text: str, image_path: Optional[str],
) -> Tuple[str, dict]:
    """
    Matches qwenVL2.py inference block exactly.
    prompt_text is the fully-formatted single-turn text;
    we wrap it in one user message alongside the optional image.
    """
    import torch
    from PIL import Image

    if model not in _HF_CACHE:
        _HF_CACHE[model] = _load_qwen2vl(model)
    mdl, proc, device = _HF_CACHE[model]

    if image_path and os.path.exists(image_path):
        pil_image = Image.open(image_path)
        messages = [{
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text},
            ],
        }]
        images = [pil_image]
    else:
        messages = [{
            "role": "user",
            "content": [{"type": "text", "text": prompt_text}],
        }]
        images = None

    text = proc.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = proc(
        text=[text], images=images,
        return_tensors="pt", padding=True,
    ).to(device)

    with torch.no_grad():
        out = mdl.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,   # greedy — paper §4.1
        )

    n_in = int(inputs.input_ids.shape[1])
    n_out = int(out.shape[1]) - n_in
    response = proc.batch_decode(
        out[:, n_in:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,   # matches qwenVL2.py
    )[0].strip()

    return response, {
        "prompt_tokens": n_in, "completion_tokens": n_out,
        "total_tokens": n_in + n_out,
    }


def _openai_chat(
    *, model: str, prompt_text: str, image_path: Optional[str],
) -> Tuple[str, dict]:
    from openai import OpenAI
    client = OpenAI()
    if image_path and os.path.exists(image_path):
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        content = [
            {"type": "text", "text": prompt_text},
            {"type": "image_url",
             "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]
    else:
        content = prompt_text
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": content}],
        max_tokens=512,
    )
    text = resp.choices[0].message.content or ""
    usage = {}
    if getattr(resp, "usage", None):
        usage = {
            "prompt_tokens":     resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "total_tokens":      resp.usage.total_tokens,
        }
    return text, usage


def _mock_chat(
    *, model: str, prompt_text: str, image_path: Optional[str],
) -> Tuple[str, dict]:
    """Deterministic stub — no GPU, no API key."""
    rng = random.Random(hash(prompt_text[:80]) & 0xFFFF_FFFF)
    # Detect role from the END of prompt_text (the completion marker)
    stripped = prompt_text.rstrip()
    is_solver = stripped.endswith("SOLVER: ")
    n_solver_turns = prompt_text.count("SOLVER: ") - 1  # subtract final marker

    if is_solver:
        if n_solver_turns <= 0:
            syms = rng.sample(["@", "#", "$", "%", "?", "A", "B", "C"], 4)
            resp = (
                f"I can see four symbols in a 2x2 grid. "
                f"Top-left: {syms[0]}, top-right: {syms[1]}, "
                f"bottom-left: {syms[2]}, bottom-right: {syms[3]}."
            )
        else:
            actions = [
                "press_top_left_button", "press_top_right_button",
                "press_bottom_left_button", "press_bottom_right_button",
            ]
            rng.shuffle(actions)
            resp = "\n".join(actions)
    else:
        order = [
            "press_top_left_button", "press_top_right_button",
            "press_bottom_left_button", "press_bottom_right_button",
        ]
        rng.shuffle(order)
        resp = "Press the buttons in this order:\n" + "\n".join(order)

    return resp, {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100}


PROVIDERS = {
    "huggingface": _huggingface_chat,
    "openai":      _openai_chat,
    "mock":        _mock_chat,
}


# ─────────────────────────────────────────────────────────────────────────
# Agent base class
# ─────────────────────────────────────────────────────────────────────────

@dataclass
class PilotAgent:
    role:          str
    model:         str
    system_prompt: str
    provider:      str = "huggingface"
    conversation:  list = field(default_factory=list)
    token_usage:   dict = field(default_factory=lambda: {
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
    })

    def clear(self):
        self.conversation = []
        self.token_usage = {
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        }

    def _build_prompt_text(
        self,
        actions: Optional[Union[List[str], dict]] = None,
    ) -> str:
        """
        Reconstructs get_conversation_history_string() from the original
        COMMA agent.py (concatenated format, model='qwenVL').

        SOLVER result:
          The available actions are:
          press_top_left_button
          ...

          When you want to perform an action, follow this format:
          action_name


          You are the solver in a cooperative game...

          SOLVER: [prev turn]

          EXPERT: [prev turn]

          SOLVER: 

        EXPERT result (no actions, manual already in system_prompt):
          You are the expert... ONLY FINISH THE EXPERT'S DIALOGUE.

          [Keypad column table injected by run_pilot_headless.py]

          SOLVER: [prev turn]

          EXPERT: 
        """
        # ── Build llm_input (prompt + history + role marker) ──────────────
        # system_prompt for solver = task prompt only
        # system_prompt for expert = task prompt + "\n\n<manual header>\n" + manual
        # (injected by run_pilot_headless.py)
        # Matches COMMA: `llm_input = f"{self.prompt}\n\n"` (no manual for solver)
        #                            `f"{self.prompt}\n\n{self.manual}\n\n"` (expert)
        llm_input = f"{self.system_prompt}\n\n"

        # Replay full conversation history with COMMA speaker labels
        # Matches: `llm_input += f"{mess['from']}: {mess['value']}\n\n"`
        for entry in self.conversation:
            speaker = entry.get("from", "")
            value   = entry.get("value", "")
            llm_input += f"{speaker}: {value}\n\n"

        # Final role marker — model completes from here
        # Matches: `llm_input += f"{self.role}: "`
        llm_input += f"{self.role}: "

        # ── Prepend action string for solver (COMMA format) ───────────────
        if self.role == "SOLVER" and actions is not None:
            if isinstance(actions, dict):
                action_names = list(actions.keys())
            else:
                action_names = list(actions)

            if action_names:
                # Matches original COMMA exactly:
                #   action_string  = "The available actions are:\n" + names + "\n\n"
                #   action_string += "When you want to perform an action, ...\naction_name\n\n"
                #   return f"{action_string}\n{llm_input}"
                action_string = (
                    "The available actions are:\n"
                    + "\n".join(action_names)
                    + "\n\n"
                    + "When you want to perform an action, follow this format:\n"
                    + "action_name\n\n"
                )
                return f"{action_string}\n{llm_input}"

        return llm_input

    def _call(
        self,
        image_path: Optional[str] = None,
        actions: Optional[Union[List[str], dict]] = None,
    ) -> Tuple[str, dict]:
        prompt_text = self._build_prompt_text(actions)
        fn = PROVIDERS[self.provider]
        text, usage = fn(
            model=self.model,
            prompt_text=prompt_text,
            image_path=image_path,
        )
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            self.token_usage[k] = self.token_usage.get(k, 0) + usage.get(k, 0)
        return text, usage


# ─────────────────────────────────────────────────────────────────────────
# Concrete agents
# ─────────────────────────────────────────────────────────────────────────

class SolverAgent(PilotAgent):
    def respond(self, image_path: Optional[str], actions) -> str:
        text, _ = self._call(image_path=image_path, actions=actions)
        return text


class ExpertAgent(PilotAgent):
    def respond(self, image_path: Optional[str] = None,
                actions=None) -> str:
        text, _ = self._call(image_path=None, actions=None)
        return text


# ─────────────────────────────────────────────────────────────────────────
# Action parser — exact-string matching (COMMA §4.1)
# ─────────────────────────────────────────────────────────────────────────

def parse_actions_from_message(message: str, valid_actions) -> List[str]:
    """
    Extract valid action names from message, preserving order.
    valid_actions may be a list or dict (keys are action names).
    """
    if isinstance(valid_actions, dict):
        valid_actions = list(valid_actions.keys())
    found: List[Tuple[int, str]] = []
    for action in valid_actions:
        for m in re.finditer(re.escape(action), message):
            found.append((m.start(), action))
    found.sort()
    return [a for _, a in found]
