import json, os
from dataclasses import dataclass, field, asdict
from typing import List

_HERE = os.path.dirname(os.path.abspath(__file__))   # pilot/
_ROOT = os.path.dirname(_HERE)                        # COMMA root

_PROMPTS = os.path.join(_ROOT, "config", "pilot_prompts_v1.json") # Change prompt file here


@dataclass
class PilotConfig:
    baselines:    List[str] = field(default_factory=lambda: ["original"])
    puzzles:      List[str] = field(default_factory=lambda: ["keypad"])
    num_episodes: int  = 30
    base_seed:    int  = 42
    solver_model: str  = "Qwen/Qwen2-VL-7B-Instruct"
    expert_model: str  = "Qwen/Qwen2-VL-7B-Instruct"
    api_provider: str  = "huggingface"
    max_turns:    int  = 10
    max_mistakes: int  = 3
    output_dir:   str  = "pilot_results"
    save_images:  bool = True

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            data = json.load(f)
        valid = {k: v for k, v in data.items()
                 if k in cls.__dataclass_fields__ and not k.startswith("_")}
        return cls(**valid)

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


def _prompts():
    with open(_PROMPTS) as f:
        return json.load(f)

def get_solver_prompt(baseline):
    return _prompts()["solver_prompts"][baseline]

def get_expert_prompt():
    return _prompts()["expert_prompt"]