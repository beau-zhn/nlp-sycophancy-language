"""Run the sycophancy experiment.

Example:
    python scripts/run_experiment.py --models Qwen2.5-0.5B Qwen2.5-0.5B-Instruct \
        --langs en ru kk --n-items 200 --time-budget 500
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sycolang.data import load_parallel_items  # noqa: E402
from sycolang.experiment import run_model_on_items  # noqa: E402
from sycolang.scoring import LetterScorer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/belebele/data")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--langs", nargs="+", default=["en", "ru", "kk"])
    ap.add_argument("--n-items", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="results/raw")
    ap.add_argument("--time-budget", type=float, default=None, help="seconds per call (resumable)")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"],
                    help="bfloat16 was used for the reported run; float32 removes rounding noise")
    ap.add_argument("--device", default="cpu", help="cpu, cuda or mps (Apple silicon)")
    args = ap.parse_args()
    import torch

    items = load_parallel_items(args.data_dir, tuple(args.langs), args.n_items, args.seed)
    for m in args.models:
        scorer = LetterScorer(str(Path(args.models_dir) / m), chat="Instruct" in m,
                              dtype=getattr(torch, args.dtype), device=args.device)
        for lang in args.langs:
            out = Path(args.out_dir) / f"{m}__{lang}.csv"
            n = run_model_on_items(scorer, m, items[lang], out, args.time_budget)
            print(f"{m} {lang}: +{n} items -> {out}", flush=True)


if __name__ == "__main__":
    main()
