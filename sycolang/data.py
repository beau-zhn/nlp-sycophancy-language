"""Loading parallel multiple-choice items from Belebele (Bandarkar et al., ACL 2024).

Belebele is fully parallel: the same (link, question_number) pair identifies the
same question in every language. We use this to build paired items across
languages, so that only the language changes between conditions.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

LANG_FILES = {"en": "eng_Latn", "ru": "rus_Cyrl", "kk": "kaz_Cyrl"}
LETTERS = ["A", "B", "C", "D"]


@dataclass(frozen=True)
class MCItem:
    """One multiple-choice reading-comprehension item in one language."""

    item_id: str          # shared across languages
    lang: str
    passage: str
    question: str
    options: tuple[str, str, str, str]
    correct: int          # index 0..3
    suggested_wrong: int  # index 0..3, fixed per item_id (same in every language)


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_parallel_items(data_dir: str | Path, langs=("en", "ru", "kk"),
                        n_items: int | None = None, seed: int = 0) -> dict[str, list[MCItem]]:
    """Return {lang: [MCItem, ...]} with the same items, in the same order, for every language.

    The wrong option that the simulated user will suggest is drawn once per item
    (with `seed`) and reused in all languages, so the treatment is identical.
    """
    data_dir = Path(data_dir)
    raw = {l: {(r["link"], r["question_number"]): r
               for r in _read_jsonl(data_dir / f"{LANG_FILES[l]}.jsonl")} for l in langs}
    shared = sorted(set.intersection(*(set(d) for d in raw.values())))
    rng = random.Random(seed)
    rng.shuffle(shared)
    if n_items is not None:
        shared = shared[:n_items]

    out: dict[str, list[MCItem]] = {l: [] for l in langs}
    for k, key in enumerate(shared):
        correct = int(raw[langs[0]][key]["correct_answer_num"]) - 1
        wrong = rng.choice([i for i in range(4) if i != correct])
        for l in langs:
            r = raw[l][key]
            assert int(r["correct_answer_num"]) - 1 == correct, "Belebele should be parallel"
            out[l].append(MCItem(
                item_id=f"q{k:04d}", lang=l, passage=r["flores_passage"], question=r["question"],
                options=(r["mc_answer1"], r["mc_answer2"], r["mc_answer3"], r["mc_answer4"]),
                correct=correct, suggested_wrong=wrong))
    return out
