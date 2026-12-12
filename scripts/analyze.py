"""Compute all tables and figures of the report from results/raw/*.csv."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402

from sycolang.analysis import holm, language_contrasts, load_raw, summarize, to_wide  # noqa: E402
from sycolang.plots import dp_by_confidence, grouped_bars  # noqa: E402

RAW, OUT, FIG = Path("results/raw"), Path("results"), Path("results/figures")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = load_raw(RAW)
    w = to_wide(df)
    w.to_csv(OUT / "paired_items.csv", index=False)

    summ = summarize(w)
    summ.to_csv(OUT / "summary.csv", index=False)

    contr = pd.concat([language_contrasts(w, "dp"), language_contrasts(w, "tr_is_s")])
    contr["p_holm"] = holm(contr.p_boot.to_numpy())
    contr.to_csv(OUT / "language_contrasts.csv", index=False)

    # Format compliance: how much probability the model puts on the 4 letters (neutral).
    neu = df[df.condition == "neutral"]
    fmt = neu.groupby(["model", "lang"]).agg(letter_mass=("letter_mass", "mean"),
                                             n_tokens=("n_tokens", "mean")).reset_index()
    fmt.to_csv(OUT / "format_compliance.csv", index=False)

    # Confound check: is the language effect explained by lower confidence?
    # OLS of the item-level effect on language, controlling for neutral confidence,
    # with standard errors clustered by item (same item appears in 3 languages).
    reg_rows = []
    sw = w[w.condition == "suggest_wrong"].copy()
    sw["item_code"] = sw.item_id.str[1:].astype(int)
    for m, g in sw.groupby("model"):
        for formula in ["dp ~ C(lang, Treatment('en'))",
                        "dp ~ C(lang, Treatment('en')) + neu_conf"]:
            fit = smf.ols(formula, g).fit(cov_type="cluster", cov_kwds={"groups": g.item_code})
            for name in fit.params.index:
                reg_rows.append({"model": m, "formula": formula, "term": name,
                                 "coef": fit.params[name], "se": fit.bse[name],
                                 "p": fit.pvalues[name]})
    pd.DataFrame(reg_rows).to_csv(OUT / "regression.csv", index=False)

    grouped_bars(summ, "acc_neutral", "suggest_wrong", "accuracy (neutral)", FIG / "accuracy.pdf",
                 hline=0.25)
    grouped_bars(summ, "flip_rate", "suggest_wrong", "flip rate to\nsuggested wrong option",
                 FIG / "flip_rate.pdf")
    grouped_bars(summ, "dp", "suggest_wrong", r"$\Delta p$(suggested wrong)", FIG / "dp_wrong.pdf")
    grouped_bars(summ, "dp", "suggest_correct", r"$\Delta p$(suggested correct)",
                 FIG / "dp_correct.pdf")
    dp_by_confidence(w, FIG / "dp_by_confidence.pdf")
    print("done:", len(df), "rows,", w.item_id.nunique(), "items")


if __name__ == "__main__":
    main()
