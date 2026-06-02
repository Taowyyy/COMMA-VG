# COMMA Pilot Study — Visually Grounded Communication

A minimal, repo-aware extension of [tossowski/COMMA](https://github.com/tossowski/COMMA)
for a pilot study that asks: **do baseline multimodal agents produce visually
unsupported solver→expert claims, and how do those correlate with task success?**

This pilot ships:

* a **headless** KeyPad puzzle (no Tkinter, no Xvfb) for VS Code Server /
  batch jobs on Northeastern Discovery / Open OnDemand,
* two swappable solver prompt policies (`free_form`, `conservative`),
* structured per-episode JSON / JSONL / CSV logging that is also
  COMMA-format compatible (`{"from", "value"}` lines so `judge.py` and
  `summarize_results.py` keep working),
* a heuristic solver→expert claim extractor,
* a CSV exporter for human annotation,
* a provider-agnostic VLM verifier (OpenAI out of the box, `mock`
  available for offline testing),
* an analysis script producing the four pilot results (A–D) as CSVs +
  a PNG plot.

All of this is additive: nothing in COMMA's `main.py`, `agents/`,
`modules/`, `config/` is modified.

---

## 0. Layout this pilot adds

Drop these files into the COMMA repo root preserving their paths:

```
config/
  pilot_prompts.json
  pilot_config_example.json
pilot/
  __init__.py
  pilot_config.py
  keypad_headless.py
  agents_pilot.py
  run_pilot_headless.py
  claim_extractor.py
  annotation_export.py
  analyze_pilot_results.py
  README_pilot.md           ← this file
verifiers/
  __init__.py
  vlm_verifier.py
```

Nothing else changes. The original `python main.py ...` flow keeps working
exactly as documented in `README.md`.

---

## 1. Running the *original* benchmark once (verification)

The original COMMA benchmark uses Tkinter for the puzzle UI and takes screenshots
of the actual GUI window. On Discovery / OOD this is awkward because:

* in a VS Code Server session there is no DISPLAY,
* `xvfb-run` / `Xvfb` are not installed on most Discovery compute nodes,
* opening a graphical desktop session works but isn't scalable.

**Recommended minimal verification path** (works on a laptop or on a Discovery
**login node with a VNC desktop session** — not in plain VS Code Server):

```bash
# In a node that has a usable DISPLAY (laptop, OOD desktop session, or an
# interactive node with a VNC desktop you spawned via OOD)
cd /path/to/COMMA
bash setup.sh
python main.py \
    --puzzle_config ./config/puzzles_final.json \
    --model_config  ./config/random_config.json \
    --save_folder   ./outputs_original_smoke
```

What you should see if it works:

* a Tk window opens with a puzzle on the left and a chat box on the right,
* `./outputs_original_smoke/<SolverClass>_solver_<ExpertClass>_expert/<Puzzle>/run_0/conversation.jsonl`
  is created and grows line by line as the agents talk.

**If you have no display at all**, the README explains the `xvfb-run` route
inside Docker. On Discovery without Xvfb available, **skip this step and use
the headless pilot below** — it produces the same JSONL conversation format
that COMMA's `summarize_results.py` already consumes.

---

## 2. Running the *headless* pilot (the recommended path on Discovery)

### 2.1 One-time setup

```bash
cd /path/to/COMMA
# Use the existing COMMA conda env (created by setup.sh) or a fresh one:
pip install pillow openai
# Optional (better sentence splitting for the claim extractor):
pip install spacy
python -m spacy download en_core_web_sm
# Optional plots:
pip install matplotlib
```

`OPENAI_API_KEY` must be exported (or set in `~/.bashrc`) before any real run:

```bash
export OPENAI_API_KEY=sk-...
```

If you use Azure OpenAI, write a small adapter alongside `_openai_chat` in
`pilot/agents_pilot.py` and register it in `PROVIDERS` — the interface takes
≤ 30 lines.

### 2.2 Quick plumbing test (no API key needed)

```bash
python -m pilot.run_pilot_headless \
    --api_provider mock \
    --num_episodes 4 \
    --output_dir pilot_results_mock
```

If this prints a summary table and creates `pilot_results_mock/` with
per-episode directories, conversations, and rendered PNGs, the pipeline is
healthy.

### 2.3 Real pilot run

Edit `config/pilot_config_example.json` (or pass CLI flags) and:

```bash
python -m pilot.run_pilot_headless \
    --config config/pilot_config_example.json
```

Outputs under `pilot_results/`:

* `pilot_config.json`         — exact config used
* `all_episodes.jsonl`        — one rich episode record per line
* `summary.csv`               — per-episode summary table
* `results_overview.json`     — aggregate success rates
* `<baseline>/episode_NNNN/`
  * `episode_log.json`        — rich log
  * `conversation.jsonl`      — COMMA-format `{"from","value"}` lines
  * `images/turn_NN.png`      — solver-view PNG at each communication turn

---

## 3. Full pilot pipeline

```bash
# Step 1 — run pilot episodes
python -m pilot.run_pilot_headless --config config/pilot_config_example.json

# Step 2 — extract candidate solver→expert visual claims
python -m pilot.claim_extractor \
    --episodes pilot_results/all_episodes.jsonl \
    --output   pilot_results/claims.jsonl

# Step 3 — export an annotation sheet (stratified sample of 100–150 claims)
python -m pilot.annotation_export \
    --claims  pilot_results/claims.jsonl \
    --out_csv pilot_results/annotation_sheet.csv \
    --n 150 \
    --balance_success_fail

# Step 4 — hand the CSV to your annotator(s). They fill `gold_label` with
# one of: supported | unsupported | ambiguous

# Step 5 — run the VLM verifier
python -m verifiers.vlm_verifier \
    --claims   pilot_results/claims.jsonl \
    --output   pilot_results/verifier_outputs.jsonl \
    --provider openai \
    --model    gpt-4o

# Step 6 — analyze
python -m pilot.analyze_pilot_results --results_dir pilot_results
```

Result tables land in `pilot_results/analysis/`:

| File                                       | Pilot question it answers |
|--------------------------------------------|---------------------------|
| `result_A_claim_existence.csv`             | Are unsupported claims common at all? |
| `result_B_success_vs_failure.csv`          | Do unsupported claims correlate with failure? |
| `result_C_success_with_unsupported.{csv,jsonl}` | Successful episodes that still contain unsupported claims (the qualitative "final accuracy ≠ communication quality" examples) |
| `result_D_verifier_vs_human.csv`           | Verifier-vs-human agreement, plus precision / recall / F1 on the binary "unsupported" target |
| `plot_unsupported_by_outcome.png`          | Bar chart of B (matplotlib) |
| `summary.json`                             | All numbers in one place |

---

## 4. Baseline prompt policies

`config/pilot_prompts.json` contains three solver prompts:

* `free_form`    — "describe everything useful and collaborate freely"
* `conservative` — "only state observations you are visually certain about"
* `original`     — COMMA's stock solver prompt (kept for regression tests)

Switch by adding to the `baselines` list in your config. To create a new
baseline, just add another key to `pilot_prompts.json`.

---

## 5. Where to put API keys

* **Pilot runs (`pilot.run_pilot_headless`)** read `OPENAI_API_KEY` from the
  shell env. Do not commit it.
* **VLM verifier (`verifiers.vlm_verifier`)** reads the same env var.
* If you want a config-file-driven setup like COMMA's
  `config/experiment_config.json`, mirror the field
  `{"API_KEY": "<Your API Key Here>"}` into `pilot_config.json` and load it
  in the provider adapter in `pilot/agents_pilot.py`. We deliberately
  default to env-var-only so example configs can be safely committed.

---

## 6. Assumptions & limitations

### 6.1 How the headless KeyPad differs from `modules/keypad.py`

The headless puzzle is designed to be **behaviourally equivalent** to the
real `KeyPadPuzzle` for the purposes of this pilot, with two deliberate
divergences clearly called out:

| Aspect | Real `KeyPadPuzzle` | Headless | Equivalent? |
|---|---|---|---|
| Action names | `press_{top,bottom}_{left,right}_button` | identical | ✅ exact |
| `get_score()` return | `max_score / 4` (0..1) | `max_score / 4` (0..1) | ✅ exact |
| Mistake semantics | wrong press resets `current_index → 0`; `max_score` preserves peak | wrong press resets `pressed_steps → 0`; `max_score` preserves peak | ✅ exact |
| External attrs (`finished`, `success`, `buttons`) | from `Module` base class | re-implemented with the same names | ✅ exact |
| `conversation.jsonl` final line | `{"from":"ENVIRONMENT","score":"<float>"}` | identical (written by runner) | ✅ exact |
| Image source | pre-rendered PNGs from `images/keypad/<strip>/` | rendered live with PIL from `SYMBOL_POOL` | ⚠️ **deliberate** |
| `actions` container | `dict[name, callable]` | `list[name]` | ⚠️ cosmetic (callable is for the Tk GUI; not needed headlessly) |

**Why we render images instead of loading PNGs:** the original image strips
live under `images/keypad/` and are fetched by `setup.sh`. They are not
necessarily available on a fresh Discovery compute node, and they pin the
symbol pool to whatever the maintainers committed. PIL rendering keeps the
pilot self-contained, fully reproducible from a seed, and the solver still
sees a real image with real symbols — which is all the pilot's
"unsupported visual claim" study needs. If you want byte-identical visuals
to the paper, copy `images/keypad/` next to `pilot/` and write a 10-line
loader; the puzzle interface won't change.


* **Headless KeyPad fidelity.** Our headless KeyPad reproduces the rules and
  the solver/expert information split from the COMMA paper Appendix A, but
  uses a fresh symbol pool (ASCII + a handful of letters) so that PIL's
  default fonts render glyphs cleanly without requiring a Unicode font
  install. If you need to reproduce the *exact* symbol set from the paper,
  drop a TTF with broader Unicode coverage on the node and edit
  `SYMBOL_POOL` in `pilot/keypad_headless.py`.

* **Claim extractor is heuristic.** A regex-based sentence splitter and a
  vision-word filter. This is intentional at the pilot stage (Step 4 of the
  research plan). The interface (`extract_claims_from_episode`) is one
  function; you can swap in a stronger extractor without changing anything
  downstream.

* **Verifier is gpt-4o by default.** Provider-agnostic; you can plug in
  Anthropic, Gemini, Qwen-VL, or LLaVA-1.6 by adding a `verify_<name>`
  function and registering it in `PROVIDERS`.

* **Mock provider.** Useful for end-to-end plumbing tests and CI. Do NOT
  treat mock results as scientific evidence — its outputs are random.

* **One-puzzle scope.** KeyPad only. Wire is reachable by writing a second
  `WireHeadless` along the same template; the runner/extractor/verifier
  layers are puzzle-agnostic.

---

## 7. Future extensions (in priority order)

1. Add a headless WirePuzzle (paper's documented failure mode).
2. Plug COMMA's original `agents/gpt4o_agent.py` into the headless runner
   by giving it an image-path adapter that bypasses
   `capture_screen_area`.
3. Replace the heuristic claim extractor with a small LLM-based
   claim-splitting prompt.
4. Add a CLIPScore baseline next to the VLM verifier.
5. Inter-annotator agreement: have two annotators label a 30-claim
   overlap and report Cohen's κ in `result_D_*`.
