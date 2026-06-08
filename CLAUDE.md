# COMMA-VG — Claude Code Context

## Project (High-Level)
Studying visual grounding quality in VLM multi-agent communication.
Core claim: agents communicate visually unsupported claims, and final task accuracy alone cannot detect this.
Target venue: CVPR-level. Current phase: empirical pilot validation before building the full metric/pipeline.

## Pilot Study Context (This Repo)

### Benchmark & Tasks
- **COMMA** benchmark, two tasks:
  - **WirePuzzle** (primary): solver identifies wire colors → expert applies rule table → cut decision. Grounding errors directly cause failure.
  - **KeypadPuzzle** (cross-task comparison): completed Phase 0; SR reflects seed luck not grounding.

### 5 Baselines
| Name | Description |
|------|-------------|
| `original` | COMMA paper control |
| `free_form` | solver describes freely |
| `conservative` | solver only states visually certain facts |
| `guided_action` | explicit describe-then-wait protocol |
| `no_expert` | ablation: single agent with image + manual |

### 4 Models
- `Qwen2-VL-7B-Instruct` (baseline, reproduced paper result)
- `Qwen3.5-9B`
- `Qwen3-VL-30B-A3B-Instruct`
- `google/gemma-4-26B-A4B-it`

> ⚠️ Qwen3.5 and Gemma4 require PyTorch ≥ 2.4 + transformers@main. May need to run in a separate conda env. 

### Key Files
- `pilot/run_pilot_headless.py` — episode orchestrator (main entry point)
- `pilot/agents_pilot.py` — agent class; uses single-turn text-completion format (NOT multi-turn chat)
- `config/pilot_prompts_v1.json` — 5 solver prompts + 1 expert prompt
- `config/pilot_config_v1_qwen2vl7b.json` — Phase 1 run config
- `pilot/claim_extractor_sim.py` — extracts visual claims from solver turns
- `verifiers/vlm_verifier.py` — automatic grounding check

### Output Structure
`results_v1/{model_name}/{puzzle_name}/{baseline_name}/episode_NNNN/`

### Phase 0 Key Findings
- `original` prompt best (SR 10%, grounding 56.5%); `free_form` worst (SR 0%, loops 77%)
- Keypad SR = seed luck, not grounding quality → Wire is the real test
- Description volume ≠ grounding quality

## Next Actions (Phase 1)
1. Run Wire + Keypad × 5 baselines × 4 models (600 episodes total)
2. Human annotate claims (`original` + `conservative` first)
3. Run VLM verifier → compare with human labels
4. Grounding analysis: does grounding accuracy predict SR on Wire/Keypad?

## Rules
- Never modify files outside `pilot/`, `verifiers/`, `config/`, `analysis/`
- Always explain changes before making them!
- Results go to `/mnt/store/wtao7/results/`
- Datasets go to `/mnt/store/wtao7/datasets/`