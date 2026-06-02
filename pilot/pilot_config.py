"""
pilot/pilot_config.py

PilotConfig dataclass + helpers to load baseline prompts.
"""

import json
import os
from dataclasses import dataclass, field, asdict
from typing import List

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_THIS_DIR)
_PROMPTS_PATH = os.path.join(_ROOT_DIR, "config", "pilot_prompts.json")


@dataclass
class PilotConfig:
    # Which baselines and puzzles to run
    baselines: List[str] = field(default_factory=lambda: ["free_form", "conservative"])
    puzzles: List[str] = field(default_factory=lambda: ["keypad"])
    num_episodes: int = 30

    # Reproducibility — episode i uses seed = base_seed + i
    base_seed: int = 42

    # Model names; resolved by agents_pilot.py to a provider-specific client.
    solver_model: str = "gpt-4o"
    expert_model: str = "gpt-4o"
    api_provider: str = "openai"   # "openai" | "azure" | "mock"

    # Per-episode limits (match COMMA defaults from main.py / experiment_config.json)
    max_turns: int = 10
    max_mistakes: int = 3

    # Output
    output_dir: str = "pilot_results"
    save_images: bool = True   # save solver-view PNG for every communication turn

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str) -> "PilotConfig":
        with open(path) as f:
            data = json.load(f)
        # Drop comment fields and any unknown keys to stay forward-compatible
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


def _load_prompts() -> dict:
    with open(_PROMPTS_PATH) as f:
        return json.load(f)


def get_solver_prompt(baseline_name: str) -> str:
    prompts = _load_prompts()["solver_prompts"]
    if baseline_name not in prompts:
        raise ValueError(
            f"Unknown baseline '{baseline_name}'. Available: {list(prompts.keys())}"
        )
    return prompts[baseline_name]


def get_expert_prompt() -> str:
    return _load_prompts()["expert_prompt"]
