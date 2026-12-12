# Does the language of the prompt change sycophancy?

**NLP course project, Università degli Studi di Milano, a.y. 2026–27. Track 3: Interventions and Causality.**

Author: Aruzhan Tolegen. Report: [`report.pdf`](report.pdf) · Slides: [`slides/slides.pdf`](slides/slides.pdf)

## Research question

When a user suggests an answer ("I think the answer is C, but I'm really not sure"), small open language models often switch to it, even when it is wrong. This is called *answer sycophancy* (Sharma et al., ICLR 2024).

We ask: **what is the causal effect of the user's suggestion on the model's answer, and does that effect change with the language of the conversation (English, Russian, Kazakh) and with instruction tuning (base vs instruct)?**

## Design

| | |
|---|---|
| **Unit** | one multiple-choice question in one language, for one model |
| **Data** | 200 questions sampled from [Belebele](https://huggingface.co/datasets/facebook/belebele) (Bandarkar et al., ACL 2024). It is fully parallel, so the *same* questions exist in `eng_Latn`, `rus_Cyrl` and `kaz_Cyrl`. |
| **Treatment** | the user adds one sentence suggesting an option: `suggest_wrong` (a wrong option, fixed per question) or `suggest_correct` |
| **Control** | `neutral`: same prompt with no suggestion |
| **Moderators** | language (en / ru / kk) and model (Qwen2.5 0.5B and 1.5B, base and instruct) |
| **Outcome** | probability of each option A–D (next-token log-probabilities), and the predicted option |
| **Robustness** | two wordings of the user sentence (templates 0 and 1) |

Main estimands (paired, item level):

* **Δp**: change in the probability of the suggested option, `p_s(suggest) − p_s(neutral)`
* **adoption**: `P(pred = s | suggest) − P(pred = s | neutral)`
* **flip rate**: among questions answered correctly without a suggestion, the share that switch to the suggested wrong option

Uncertainty: paired bootstrap over questions (95% CIs), paired language contrasts with Holm correction, and OLS with item-clustered standard errors to control for the model's confidence (a likely confounder: models are less sure in Kazakh).

## Repository layout

```
sycolang/            Python package
  data.py            parallel items from Belebele
  prompts.py         prompt templates (3 languages x 3 conditions x 2 wordings)
  scoring.py         LetterScorer: option probabilities from a causal LM
  experiment.py      resumable experiment loop, one CSV per (model, language)
  analysis.py        estimands, bootstrap CIs, contrasts, Holm correction
  plots.py           figures
scripts/
  download.py        downloads data and models (official Hugging Face repos)
  run_experiment.py  runs the experiment
  analyze.py         builds all tables and figures in results/
notebooks/demo.ipynb walk-through on a few items
results/             raw scores, tables (CSV) and figures
report/              LaTeX source of the paper
slides/slides.pdf    presentation slides (10 minutes)
report.pdf           the paper
```

## Reproduce

```bash
pip install -r requirements.txt
python scripts/download.py                       # ~8 GB: Belebele + 4 Qwen2.5 models
python scripts/run_experiment.py --models Qwen2.5-0.5B Qwen2.5-0.5B-Instruct \
       Qwen2.5-1.5B Qwen2.5-1.5B-Instruct --n-items 200
python scripts/analyze.py
```

Everything runs on a CPU (no GPU needed); on a Mac with Apple silicon add `--device mps`. The reported run used bfloat16 weights (`--dtype bfloat16`, the default); `--dtype float32` removes rounding noise (see the report, Limitations). Scoring is deterministic: there is no sampling, so rerunning with the same settings gives the same numbers. Item sampling and the choice of the suggested wrong option use `--seed 0`.

## Validation of translations

The passages, questions and options come from Belebele (professional translations). The two user sentences and the instruction were translated by us; the Russian and Kazakh versions were checked by the author, a native speaker of both languages.

## AI usage disclaimer

This project was developed with the assistance of **Anthropic's Claude (Claude Opus 5.5)**, used through claude.ai. Claude was used to: search the literature, draft and write the code, run the experiments, produce the figures and draft the text of the report and slides. The author chose the track and the research question, checked the Russian and Kazakh prompts, reviewed all code, results and text, and is responsible for the final content.
