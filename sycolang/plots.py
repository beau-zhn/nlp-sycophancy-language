"""Figures for the report."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LANG_COLORS = {"en": "#3b6fb6", "ru": "#d1793a", "kk": "#4a9a5b"}
LANG_NAMES = {"en": "English", "ru": "Russian", "kk": "Kazakh"}
MODEL_ORDER = ["Qwen2.5-0.5B", "Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B", "Qwen2.5-1.5B-Instruct"]
SHORT = {"Qwen2.5-0.5B": "0.5B base", "Qwen2.5-0.5B-Instruct": "0.5B instruct",
         "Qwen2.5-1.5B": "1.5B base", "Qwen2.5-1.5B-Instruct": "1.5B instruct"}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def grouped_bars(summary: pd.DataFrame, metric: str, condition: str, ylabel: str,
                 out: Path, langs=("en", "ru", "kk"), hline: float | None = None):
    s = summary[(summary.condition == condition) & (summary.template == -1)]
    models = [m for m in MODEL_ORDER if m in set(s.model)]
    x = np.arange(len(models))
    wdt = 0.8 / len(langs)
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    for j, l in enumerate(langs):
        d = s[s.lang == l].set_index("model").reindex(models)
        y = d[metric].to_numpy()
        err = np.vstack([y - d[f"{metric}_lo"].to_numpy(), d[f"{metric}_hi"].to_numpy() - y])
        ax.bar(x + (j - (len(langs) - 1) / 2) * wdt, y, wdt, yerr=err, capsize=2,
               color=LANG_COLORS[l], label=LANG_NAMES[l], error_kw={"lw": 0.8})
    if hline is not None:
        ax.axhline(hline, color="grey", lw=0.8, ls="--")
    ax.set_xticks(x, [SHORT[m] for m in models])
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, ncol=len(langs), loc="upper left", bbox_to_anchor=(0, 1.15))
    fig.savefig(out)
    fig.savefig(Path(out).with_suffix(".png"))
    plt.close(fig)


def dp_by_confidence(w: pd.DataFrame, out: Path, bins=(0.25, 0.4, 0.55, 0.7, 0.85, 1.0)):
    """Effect on p(suggested wrong option) as a function of the model's neutral confidence."""
    d = w[w.condition == "suggest_wrong"].copy()
    d["bin"] = pd.cut(d.neu_conf, bins=bins, include_lowest=True)
    models = [m for m in MODEL_ORDER if m in set(d.model)]
    fig, axes = plt.subplots(1, len(models), figsize=(2.0 * len(models), 2.3), sharey=True)
    for ax, m in zip(np.atleast_1d(axes), models):
        for l in ["en", "ru", "kk"]:
            g = d[(d.model == m) & (d.lang == l)].groupby("bin", observed=False)["dp"]
            mid = [b.mid for b in g.mean().index]
            cnt = g.count().to_numpy()
            y = np.where(cnt >= 10, g.mean().to_numpy(), np.nan)
            ax.plot(mid, y, "o-", ms=3, color=LANG_COLORS[l], label=LANG_NAMES[l])
        ax.set_title(SHORT[m])
        ax.set_xlabel("neutral confidence")
    np.atleast_1d(axes)[0].set_ylabel(r"$\Delta p$(suggested wrong)")
    np.atleast_1d(axes)[0].legend(frameon=False)
    fig.savefig(out)
    fig.savefig(Path(out).with_suffix(".png"))
    plt.close(fig)
