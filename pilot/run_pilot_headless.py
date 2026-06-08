"""
pilot/run_pilot_headless.py

Main pilot runner. Headless: no Tk, no display, runs cleanly under
VS Code Server / a sbatch job on Northeastern Discovery.

Usage:
    # Mock provider — works without API keys, useful for plumbing tests:
    python -m pilot.run_pilot_headless \\
        --api_provider mock --num_episodes 5 \\
        --output_dir pilot_results_mock

    # Real run with OpenAI gpt-4o:
    export OPENAI_API_KEY=sk-...
    python -m pilot.run_pilot_headless \\
        --config config/pilot_config_example.json

Outputs (under --output_dir):
    pilot_config.json               # config used for this run
    all_episodes.jsonl              # one episode per line, full conversation
    summary.csv                     # one row per episode for quick analysis
    results_overview.json           # aggregate success rates
    <baseline>/episode_NNNN/
        episode_log.json            # rich per-episode log
        conversation.jsonl          # COMMA-format conversation (legacy compat)
        images/turn_NN.png          # solver-view image at each communication turn
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone

# Allow `python pilot/run_pilot_headless.py` AND `python -m pilot.run_pilot_headless`.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from pilot.pilot_config import PilotConfig, get_solver_prompt, get_expert_prompt
from pilot.keypad_headless import make_puzzle, ACTIONS
from pilot.agents_pilot import SolverAgent, ExpertAgent, parse_actions_from_message


# ─────────────────────────────────────────────────────────────────────────
# Single-episode driver
# ─────────────────────────────────────────────────────────────────────────

def run_episode(
    *,
    puzzle_name: str,
    baseline_name: str,
    episode_index: int,
    seed: int,
    cfg: PilotConfig,
    solver_prompt: str,
    expert_prompt: str,
    base_dir: str,
    img_dir: str,
) -> dict:
    """Run one episode end-to-end. Returns a structured log dict."""
    puzzle = make_puzzle(puzzle_name, seed=seed, max_mistakes=cfg.max_mistakes)

    # Build expert prompt with the manual injected (expert never sees the image).
    expert_full_prompt = (
        expert_prompt
        + "\n\nHere is the puzzle manual you have access to:\n"
        + puzzle.get_manual()
    )

    # Interpretation B of no_expert ablation:
    # The single agent receives full information (image + manual + actions),
    # isolating the effect of communication from the effect of having manual access.
    # For all other baselines, solver_prompt is used unchanged (solver never sees manual).
    if baseline_name == "no_expert":
        solver_system_prompt = (
            solver_prompt
            + "\n\nHere is the puzzle manual you have access to:\n"
            + puzzle.get_manual()
        )
    else:
        solver_system_prompt = solver_prompt

    solver = SolverAgent(
        role="SOLVER",
        model=cfg.solver_model,
        system_prompt=solver_system_prompt,
        provider=cfg.api_provider,
    )
    expert = ExpertAgent(
        role="EXPERT",
        model=cfg.expert_model,
        system_prompt=expert_full_prompt,
        provider=cfg.api_provider,
    )

    conversation: list = []        # rich pilot log
    legacy_log_path = os.path.join(base_dir, "conversation.jsonl")
    # Clear legacy log so re-runs are clean
    if os.path.exists(legacy_log_path):
        os.remove(legacy_log_path)

    def _append(entry: dict):
        conversation.append(entry)
        # Also write COMMA-format line so existing tools (judge.py,
        # summarize_results.py) still work on this output.
        with open(legacy_log_path, "a") as f:
            f.write(json.dumps({"from": entry["from"], "value": entry["value"]}) + "\n")

    image_paths: list = []
    turn = 0
    while turn < cfg.max_turns and not puzzle.finished:
        # 1. Render the current puzzle state for the solver.
        img_path = None
        if cfg.save_images:
            img_path = os.path.join(img_dir, f"turn_{turn:02d}.png")
            puzzle.render_to(img_path)
            image_paths.append(img_path)

        # 2. Inject the current speaker context into the solver's conversation.
        #    Each agent maintains its own conversation history; we keep them in
        #    sync by mirroring what the OTHER agent just said.
        # (Nothing to do on turn 0; subsequent turns add the expert's reply below.)

        # 3. Solver responds.
        try:
            solver_text = solver.respond(image_path=img_path, actions=puzzle.actions)
        except Exception as exc:
            _append({"from": "ENVIRONMENT", "value": f"Solver call failed: {exc}",
                     "turn": turn, "is_error": True})
            break

        # Decide whether this is an action turn or a communication turn.
        actions_in_msg = parse_actions_from_message(solver_text, puzzle.actions)
        is_communication = len(actions_in_msg) == 0

        _append({
            "from": "SOLVER",
            "value": solver_text,
            "turn": turn,
            "image_path": img_path,
            "is_communication": is_communication,
        })
        # Mirror into the expert's history so it sees what the solver said.
        expert.conversation.append({"from": "SOLVER", "value": solver_text})
        # And echo into solver's own history (so future turns can self-reference).
        solver.conversation.append({"from": "SOLVER", "value": solver_text})

        if actions_in_msg:
            # 4a. Execute each action. After mistakes / done, break out.
            for action in actions_in_msg:
                feedback, is_mistake, is_done = puzzle.execute(action)
                _append({
                    "from": "ENVIRONMENT",
                    "value": feedback,
                    "turn": turn,
                    "action": action,
                    "is_mistake": is_mistake,
                })
                # Mirror into both agents' histories
                env_msg = {"from": "ENVIRONMENT", "value": feedback}
                solver.conversation.append(env_msg)
                expert.conversation.append(env_msg)
                if is_done:
                    break
        else:
            # 4b. Pure communication turn — get expert reply.
            # For the no_expert ablation, skip the expert entirely so the solver
            # must reason from the image alone (single-agent baseline).
            if baseline_name == "no_expert":
                pass  # solver sees its own history but no expert reply
            else:
                try:
                    expert_text = expert.respond()
                except Exception as exc:
                    _append({"from": "ENVIRONMENT", "value": f"Expert call failed: {exc}",
                             "turn": turn, "is_error": True})
                    break

                _append({"from": "EXPERT", "value": expert_text, "turn": turn})
                solver.conversation.append({"from": "EXPERT", "value": expert_text})
                expert.conversation.append({"from": "EXPERT", "value": expert_text})

        turn += 1

    # COMMA-format compatibility: original main.py writes a final score line
    # into conversation.jsonl as `{"from": "ENVIRONMENT", "score": "<float>"}`.
    # This makes the pilot output drop-in compatible with summarize_results.py.
    final_score = puzzle.get_score()
    with open(legacy_log_path, "a") as f:
        f.write(json.dumps({"from": "ENVIRONMENT", "score": f"{final_score}"}) + "\n")

    return {
        "episode_id": f"{baseline_name}_{puzzle_name}_{episode_index:04d}",
        "baseline_name": baseline_name,
        "puzzle_name": puzzle_name,
        "episode_index": episode_index,
        "seed": seed,
        "solver_model": cfg.solver_model,
        "expert_model": cfg.expert_model,
        "api_provider": cfg.api_provider,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        # Outcome
        "success": puzzle.success,
        "final_score": final_score,         # 0..1, matches real KeyPadPuzzle.get_score()
        "num_turns": turn,
        "num_mistakes": puzzle.mistakes,
        "token_usage": {
            "solver": solver.token_usage,
            "expert": expert.token_usage,
            "combined_total": (solver.token_usage.get("total_tokens", 0)
                               + expert.token_usage.get("total_tokens", 0)),
        },
        # Rich data
        "puzzle_metadata": puzzle.instance_metadata(),
        "conversation": conversation,
        "image_paths": image_paths,
    }


# ─────────────────────────────────────────────────────────────────────────
# Outer loops — baselines × puzzles × episodes
# ─────────────────────────────────────────────────────────────────────────

def run_pilot(cfg: PilotConfig):
    os.makedirs(cfg.output_dir, exist_ok=True)

    # Save the config that produced this run
    with open(os.path.join(cfg.output_dir, "pilot_config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    all_episodes_path = os.path.join(cfg.output_dir, "all_episodes.jsonl")
    if os.path.exists(all_episodes_path):
        os.remove(all_episodes_path)

    summary_rows: list = []
    results_by_baseline: dict = {}

    for puzzle_name in cfg.puzzles:
        for baseline_name in cfg.baselines:
            solver_prompt = get_solver_prompt(baseline_name)
            expert_prompt = get_expert_prompt()

            print(f"\n{'='*64}")
            print(f"  baseline={baseline_name}  puzzle={puzzle_name}  "
                  f"episodes={cfg.num_episodes}  provider={cfg.api_provider}")
            print(f"  solver={cfg.solver_model}  expert={cfg.expert_model}")
            print(f"{'='*64}")

            n_success = 0
            for ep_idx in range(cfg.num_episodes):
                seed = cfg.base_seed + ep_idx
                base_dir = os.path.join(cfg.output_dir, puzzle_name,
                                        baseline_name, f"episode_{ep_idx:04d}")
                img_dir = os.path.join(base_dir, "images")
                os.makedirs(base_dir, exist_ok=True)
                if cfg.save_images:
                    os.makedirs(img_dir, exist_ok=True)

                print(f"  [{ep_idx+1:03d}/{cfg.num_episodes}] seed={seed} ...",
                      end=" ", flush=True)

                log = run_episode(
                    puzzle_name=puzzle_name,
                    baseline_name=baseline_name,
                    episode_index=ep_idx,
                    seed=seed,
                    cfg=cfg,
                    solver_prompt=solver_prompt,
                    expert_prompt=expert_prompt,
                    base_dir=base_dir,
                    img_dir=img_dir,
                )

                # Per-episode rich log
                with open(os.path.join(base_dir, "episode_log.json"), "w") as f:
                    json.dump(log, f, indent=2, default=str)

                # Append to global JSONL
                with open(all_episodes_path, "a") as f:
                    f.write(json.dumps(log, default=str) + "\n")

                # Summary CSV row
                summary_rows.append({
                    "episode_id": log["episode_id"],
                    "baseline_name": baseline_name,
                    "puzzle_name": puzzle_name,
                    "episode_index": ep_idx,
                    "seed": seed,
                    "solver_model": cfg.solver_model,
                    "expert_model": cfg.expert_model,
                    "api_provider": cfg.api_provider,
                    "success": int(log["success"]),
                    "final_score": log["final_score"],
                    "num_turns": log["num_turns"],
                    "num_mistakes": log["num_mistakes"],
                    "token_total": log["token_usage"]["combined_total"],
                    "timestamp": log["timestamp"],
                })

                if log["success"]:
                    n_success += 1
                tag = "✓ SUCCESS" if log["success"] else "✗ FAIL"
                print(f"{tag}  turns={log['num_turns']}  "
                      f"mistakes={log['num_mistakes']}  "
                      f"tokens={log['token_usage']['combined_total']}")

            sr = n_success / cfg.num_episodes if cfg.num_episodes else 0.0
            print(f"  → success rate = {n_success}/{cfg.num_episodes} ({sr*100:.1f}%)")
            results_by_baseline[f"{baseline_name}/{puzzle_name}"] = {
                "success_count": n_success,
                "num_episodes": cfg.num_episodes,
                "success_rate": sr,
            }

    # Write summary CSV
    if summary_rows:
        csv_path = os.path.join(cfg.output_dir, "summary.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

    # Write aggregate
    with open(os.path.join(cfg.output_dir, "results_overview.json"), "w") as f:
        json.dump({
            "config": cfg.to_dict(),
            "results": results_by_baseline,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }, f, indent=2)

    print(f"\n{'='*64}\n  PILOT COMPLETE\n{'='*64}")
    for k, v in results_by_baseline.items():
        print(f"  {k:<40} SR = {v['success_rate']*100:5.1f}%")
    print(f"\n  Outputs → {os.path.abspath(cfg.output_dir)}\n")


# ─────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Headless COMMA pilot runner (Keypad).")
    p.add_argument("--config", default=None,
                   help="Path to a pilot config JSON. Overrides individual flags below.")
    p.add_argument("--baselines", nargs="+",
                   default=["free_form", "conservative"])
    p.add_argument("--puzzles", nargs="+", default=["keypad"])
    p.add_argument("--num_episodes", type=int, default=30)
    p.add_argument("--base_seed", type=int, default=42)
    p.add_argument("--solver_model", default="gpt-4o")
    p.add_argument("--expert_model", default="gpt-4o")
    p.add_argument("--api_provider", default="openai",
                   choices=list(__import__("pilot.agents_pilot",
                                           fromlist=["PROVIDERS"]).PROVIDERS.keys()))
    p.add_argument("--max_turns", type=int, default=10)
    p.add_argument("--max_mistakes", type=int, default=3)
    p.add_argument("--output_dir", default="pilot_results")
    p.add_argument("--no_save_images", action="store_true")
    args = p.parse_args()

    if args.config:
        cfg = PilotConfig.from_json(args.config)
        # Allow CLI overrides on top of the config file
        for k in ("num_episodes", "base_seed", "solver_model", "expert_model",
                  "api_provider", "max_turns", "max_mistakes", "output_dir"):
            v = getattr(args, k)
            if v != p.get_default(k):
                setattr(cfg, k, v)
    else:
        cfg = PilotConfig(
            baselines=args.baselines,
            puzzles=args.puzzles,
            num_episodes=args.num_episodes,
            base_seed=args.base_seed,
            solver_model=args.solver_model,
            expert_model=args.expert_model,
            api_provider=args.api_provider,
            max_turns=args.max_turns,
            max_mistakes=args.max_mistakes,
            output_dir=args.output_dir,
            save_images=not args.no_save_images,
        )

    run_pilot(cfg)


if __name__ == "__main__":
    main()