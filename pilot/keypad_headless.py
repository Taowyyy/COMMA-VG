"""
pilot/keypad_headless.py

Headless reimplementation of COMMA's KeypadPuzzle.

WHY: COMMA's original modules/<keypad_puzzle>.py creates Tkinter widgets onto
the GameManager's canvas, then takes a screenshot of the actual GUI window
via `solver.capture_screen_area(w, h)`. That flow needs a real X display
(or xvfb). On Northeastern Discovery / OOD the GUI route is impractical, so
this module renders the puzzle state directly to a PNG with Pillow and exposes
the same external surface the rest of COMMA already uses:

    puzzle.actions          # list[str]   — valid action names
    puzzle.finished         # bool        — episode is over (success OR failure)
    puzzle.success          # bool        — solved correctly
    puzzle.get_score()      # float       — 0..100 partial score
    puzzle.buttons          # always None — used as a None sentinel by main.py
    puzzle.render_to(path)  # save current solver-view image to a PNG file
    puzzle.execute(action)  # returns (feedback_str, is_mistake, is_done)
    puzzle.get_manual()     # str         — what the expert sees

KeyPad rules (from the COMMA paper, Appendix A):
- Solver sees a 2×2 grid of unique symbols.
- Expert sees four columns; only ONE column contains all four grid symbols.
- Solver must press the four buttons in the order their symbols appear from
  top to bottom in the correct column.
- We give the solver one mistake budget (`MAX_MISTAKES`) before failing the
  episode.

Headless rendering uses Pillow only — no display, no Tk.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont


# Symbol pool — uses common-ish Unicode characters that PIL's default font
# can usually render. We deliberately avoid extreme glyphs (some Devanagari /
# Tibetan) that often render as boxes with the default font, which would make
# the headless image look broken. Researchers can swap this pool for the
# original Keypad set if they install a font with broader Unicode coverage.
SYMBOL_POOL: List[str] = [
    "@", "#", "$", "%", "&", "*", "+", "=",
    "?", "!", "~", "^", "<", ">", "/", "\\",
    "{", "}", "[", "]", "A", "B", "C", "D",
    "E", "F", "G", "H", "J", "K", "L", "M",
]

ACTIONS: List[str] = [
    "press_top_left_button",
    "press_top_right_button",
    "press_bottom_left_button",
    "press_bottom_right_button",
]
# Action index = canonical position index in the 2×2 grid.
# top_left=0, top_right=1, bottom_left=2, bottom_right=3.


def _try_load_font(size: int = 36) -> ImageFont.ImageFont:
    """Best-effort load a TTF; fall back to PIL's default if none available."""
    # Try a few common Linux + Mac font paths so puzzle renders look reasonable
    # on Discovery, on a laptop, or in CI.
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


@dataclass
class KeypadPuzzleHeadless:
    """
    Headless KeypadPuzzle. Constructor takes a seed; no GameManager needed.

    Faithful-vs-divergent w.r.t. real modules/keypad.py (KeyPadPuzzle):
      ✓ same action names (press_{top|bottom}_{left|right}_button)
      ✓ same external surface (actions, finished, success, get_score(), buttons=None)
      ✓ same mistake semantics: a wrong press RESETS progress to 0, but the
        peak progress (max_score) is preserved across resets so partial credit
        is given for the best run within the episode
      ✓ same score scale: get_score() returns 0..1 (real returns max_score / 4)
      ✗ images: real version loads pre-rendered PNGs from images/keypad/<strip>/;
        this version renders ASCII/letter glyphs with PIL so the puzzle is
        self-contained and doesn't need the assets folder on disk.
        (Solver still sees a real image with real symbols, which is what the
        pilot's "unsupported visual claim" study needs.)
    """
    seed: int = 0
    max_mistakes: int = 3
    n_columns: int = 4   # number of "manual" columns the expert sees

    # ---- runtime state (populated in __post_init__ / execute) ----
    grid_symbols: List[str] = field(default_factory=list)   # 4 unique symbols in TL,TR,BL,BR order
    columns: List[List[str]] = field(default_factory=list)  # n_columns columns, each length-4
    correct_column_index: int = 0
    correct_press_order: List[int] = field(default_factory=list)  # action indices in order
    pressed_steps: int = 0     # current consecutive-correct streak (reset on mistake)
    max_score: int = 0         # peak pressed_steps ever reached this episode
    mistakes: int = 0
    finished: bool = False
    success: bool = False
    buttons = None             # sentinel; main.py iterates `puzzle.buttons` if truthy

    # Convenience surface for the rest of the pipeline
    @property
    def actions(self) -> List[str]:
        return list(ACTIONS)

    def __post_init__(self):
        rng = random.Random(self.seed)
        # 1. Pick 4 unique symbols for the solver's grid (TL, TR, BL, BR order).
        self.grid_symbols = rng.sample(SYMBOL_POOL, 4)

        # 2. Decide which column is correct.
        self.correct_column_index = rng.randrange(self.n_columns)

        # 3. Build the correct column: the 4 grid symbols in some order.
        correct_column = list(self.grid_symbols)
        rng.shuffle(correct_column)

        # 4. The correct press order is the action indices of the grid symbols
        #    in the order they appear top-to-bottom in the correct column.
        symbol_to_action_index = {sym: i for i, sym in enumerate(self.grid_symbols)}
        self.correct_press_order = [symbol_to_action_index[s] for s in correct_column]

        # 5. Build the other columns as "distractors": pick from SYMBOL_POOL
        #    such that at least one of the 4 grid symbols is missing
        #    (otherwise the column would also be a valid answer).
        self.columns = [[] for _ in range(self.n_columns)]
        for col_idx in range(self.n_columns):
            if col_idx == self.correct_column_index:
                self.columns[col_idx] = correct_column
            else:
                # Pick 4 symbols from the pool with at least one grid symbol omitted.
                missing = rng.choice(self.grid_symbols)
                others = [s for s in SYMBOL_POOL if s != missing]
                self.columns[col_idx] = rng.sample(others, 4)

    # ──────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────

    def execute(self, action: str) -> Tuple[str, bool, bool]:
        """
        Apply one action. Returns (feedback_str, is_mistake, is_done).
        Mirrors what main.py / solver.step() implicitly does.
        """
        if self.finished:
            return "Puzzle already finished.", False, True

        if action not in ACTIONS:
            # Unknown action — count as a mistake to penalise hallucinated actions.
            self.mistakes += 1
            done = self.mistakes >= self.max_mistakes
            if done:
                self.finished = True
                self.success = False
            return f"Unknown action '{action}'.", True, done

        expected_action_index = self.correct_press_order[self.pressed_steps]
        if ACTIONS.index(action) == expected_action_index:
            self.pressed_steps += 1
            if self.pressed_steps > self.max_score:
                self.max_score = self.pressed_steps
            if self.pressed_steps >= 4:
                self.finished = True
                self.success = True
                return "Puzzle successfully finished, moving on to the next puzzle ...", False, True
            return "The action was performed successfully.", False, False
        else:
            self.mistakes += 1
            # Match real KeyPadPuzzle: a wrong press RESETS progress to 0.
            # max_score is preserved so partial credit reflects the best run.
            self.pressed_steps = 0
            done = self.mistakes >= self.max_mistakes
            if done:
                self.finished = True
                self.success = False
            return "That action seems to have been a mistake.", True, done

    def get_score(self) -> float:
        """Returns 0..1, matching real KeyPadPuzzle's `max_score / 4`."""
        return self.max_score / 4.0

    def get_manual(self) -> str:
        """The expert-facing manual: shows the 4 columns row-by-row."""
        lines = ["KeyPad Puzzle Manual:",
                 "Only one column has all four symbols from the keypad.",
                 "Press the four buttons in the order their symbols",
                 "appear from top to bottom within that column.",
                 ""]
        header = "  ".join(f"Col {i+1}" for i in range(self.n_columns))
        lines.append("  " + header)
        for row in range(4):
            row_syms = "  ".join(f"  {col[row]}  " for col in self.columns)
            lines.append(f"R{row+1}" + row_syms)
        return "\n".join(lines)

    def render_to(self, out_path: str, img_size: int = 360):
        """Render the solver's view (2×2 grid only) as PNG to `out_path`."""
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        img = Image.new("RGB", (img_size, img_size), color=(170, 170, 170))
        d = ImageDraw.Draw(img)
        font = _try_load_font(size=int(img_size * 0.18))

        # Outer rectangle (matches COMMA's gray module aesthetic)
        margin = 20
        d.rectangle(
            [margin, margin, img_size - margin, img_size - margin],
            outline=(0, 0, 0), width=3, fill=(150, 150, 150),
        )

        cell = (img_size - 2 * margin - 30) // 2
        # Positions: TL, TR, BL, BR
        positions = [
            (margin + 10,                margin + 10),
            (margin + 10 + cell + 10,    margin + 10),
            (margin + 10,                margin + 10 + cell + 10),
            (margin + 10 + cell + 10,    margin + 10 + cell + 10),
        ]
        for (x, y), sym in zip(positions, self.grid_symbols):
            d.rectangle(
                [x, y, x + cell, y + cell],
                fill=(245, 245, 245), outline=(0, 0, 0), width=2,
            )
            # Centre the glyph
            try:
                bbox = d.textbbox((0, 0), sym, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                tx = x + (cell - tw) / 2 - bbox[0]
                ty = y + (cell - th) / 2 - bbox[1]
            except AttributeError:
                # Older Pillow without textbbox
                tw, th = d.textsize(sym, font=font)  # type: ignore
                tx = x + (cell - tw) / 2
                ty = y + (cell - th) / 2
            d.text((tx, ty), sym, fill=(0, 0, 0), font=font)

        img.save(out_path)
        return out_path

    # ──────────────────────────────────────────────────────────────────────
    # Metadata for logging / reproducibility
    # ──────────────────────────────────────────────────────────────────────
    def instance_metadata(self) -> dict:
        return {
            "seed": self.seed,
            "grid_symbols_TL_TR_BL_BR": list(self.grid_symbols),
            "n_columns": self.n_columns,
            "correct_column_index": self.correct_column_index,
            "correct_press_order_action_indices": list(self.correct_press_order),
            "correct_press_order_action_names": [ACTIONS[i] for i in self.correct_press_order],
            "columns": [list(c) for c in self.columns],
        }


# ─────────────────────────────────────────────────────────────────────────
# Factory used by run_pilot_headless.py
# ─────────────────────────────────────────────────────────────────────────
def make_puzzle(name: str, seed: int, max_mistakes: int = 3):
    if name == "keypad":
        return KeypadPuzzleHeadless(seed=seed, max_mistakes=max_mistakes)
    raise ValueError(
        f"Headless puzzle '{name}' not implemented yet. "
        f"Only 'keypad' is supported in the pilot."
    )
