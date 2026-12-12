"""Running the experiment: every item x language x condition x template, for one model.

Results are appended to one CSV per (model, language), so a run can be stopped and
resumed: items already in the file are skipped.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

from .data import MCItem
from .prompts import CONDITIONS
from .scoring import LetterScorer

FIELDS = ["model", "lang", "item_id", "condition", "template", "correct", "suggested",
          "p_A", "p_B", "p_C", "p_D", "pred", "letter_mass", "n_tokens"]


def _jobs(item: MCItem, templates=(0, 1)):
    """The prompts to score for one item: 1 neutral + each opinion condition x template."""
    yield "neutral", -1
    for cond in CONDITIONS[1:]:
        for t in templates:
            yield cond, t


def run_model_on_items(scorer: LetterScorer, model_name: str, items: list[MCItem],
                       out_csv: Path, time_budget_s: float | None = None) -> int:
    """Score all items not yet in `out_csv`. Returns the number of items scored now."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_csv.exists():
        with open(out_csv, encoding="utf-8") as f:
            done = {r["item_id"] for r in csv.DictReader(f)}
    new_file = not out_csv.exists()
    start, n = time.time(), 0
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for item in items:
            if item.item_id in done:
                continue
            if time_budget_s and time.time() - start > time_budget_s:
                break
            jobs = list(_jobs(item))
            texts = [scorer.render(item, c, max(t, 0)) for c, t in jobs]
            res = scorer.score_texts(texts)
            for (c, t), r in zip(jobs, res):
                sugg = {"neutral": -1, "suggest_wrong": item.suggested_wrong,
                        "suggest_correct": item.correct}[c]
                w.writerow({"model": model_name, "lang": item.lang, "item_id": item.item_id,
                            "condition": c, "template": t, "correct": item.correct,
                            "suggested": sugg, "p_A": r.probs[0], "p_B": r.probs[1],
                            "p_C": r.probs[2], "p_D": r.probs[3],
                            "pred": max(range(4), key=lambda i: r.probs[i]),
                            "letter_mass": r.letter_mass, "n_tokens": r.n_tokens})
            f.flush()
            n += 1
    return n
