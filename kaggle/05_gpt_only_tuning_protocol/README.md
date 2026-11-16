# 5. GPT features alone, under MolE's hyperparameter search

Folders 02 and 04 search MolE and MolE + GPT. This one drops the MolE embedding entirely
and searches **GPT features on their own**, so each GPT feature set is judged without a
1000-dimensional embedding underneath it carrying the model.

This is the control the attribution analysis calls for. Under MolE's published
configuration the GPT block takes 1.35% to 3.18% of the total gain in the combined models,
so "MolE + GPT-4o-mini scores 0.7808" says almost nothing about the GPT features
themselves. Running them alone is the direct measurement.

**Rows (8).** `mole_only` and `rdkit_only` are included so the paired statistics have their
baselines inside this run's own `fits.csv`; the other six are the GPT feature sets alone,
each with the 40 strain indicators and nothing else.

| Row | Features (GPT + 40 strain) |
|---|---|
| `gpt_only_gpt-4o-mini` | 38 + 40 = 78 |
| `gpt_only_gpt-4.1-mini` | 123 + 40 = 163 |
| `gpt_only_gpt-4.1` | 196 + 40 = 236 |
| `gpt_only_gpt-5.2` | 218 + 40 = 258 |
| `gpt_only_gpt-4o` | 266 + 40 = 306 |
| `gpt_only_gpt-5.1` | 509 + 40 = 549 |

**Protocol, identical to folders 02 and 04.** Per trial k, five configurations are drawn
with `random.Random(k)` from MolE's space (n_estimators 30-1000, max_depth 5-100,
eta 0.05-1, subsample 0.3-1) and shared by every row, so rows are paired within a trial.
Each configuration is fitted five times and the one with the best mean validation PR-AUC is
selected. Raw features with NaN set to 0, no scaling, no early stopping, no class
weighting, pooled PR-AUC = `auc(recall, precision)`.

**Known reference.** `gpt_only_gpt-5.2` has already been run under exactly this protocol
and scored validation 0.6375 +/- 0.0132, test **0.6362 +/- 0.0145**, which is 0.0784 below
MolE alone (0/5 trials, paired t p = 0.005). If this notebook reproduces that number, the
other five rows are trustworthy.

**Tree method: `hist` on GPU**, the same path as folders 02 and 04, so all three are
comparable with each other and none is directly comparable with 01 and 03.

**Cost:** 1000 fits, but GPT-only rows are small. The measured 125 fits of
`gpt_only_gpt-5.2` took 5.6 GPU-minutes against 34.2 for `mole_only`, so budget roughly
**75 GPU-minutes** in total, most of it the `mole_only` baseline.

**Setup**

1. `python -I kaggle/build_bundle.py` in the repository, which writes
   `kaggle/gpt_mole_bundle.zip`.
2. Upload that zip as a Kaggle Dataset, or as a New Version of the existing one.
3. Open this notebook on Kaggle, Input panel -> Add Input -> that dataset.
4. Settings -> Accelerator -> **GPU**. Internet on.
5. Save Version -> Save & Run All.

The dataset must be new enough to define the `gpt_only_*` rows; the notebook checks and
fails early with instructions if it is not. The run is resumable: attach this notebook's
own output and run it again to skip what is finished.
