# 2. MolE under their own hyperparameter tuning protocol

The same representation as folder 01, but selected by MolE's search instead of handed
their answer. This is what their protocol produces when it is re-run rather than
reported once.

Per trial k, five configurations are drawn with `random.Random(k)` from MolE's space
(n_estimators 30-1000, max_depth 5-100, eta 0.05-1, subsample 0.3-1), each is fitted five
times, and the configuration with the best mean validation PR-AUC is selected. Five
trials give a mean and a standard deviation. Raw features with NaN set to 0, no scaling,
no early stopping, no class weighting, pooled PR-AUC = `auc(recall, precision)`, exactly
as in their code.

**Expected:** validation 0.6832 +/- 0.0061 and test **0.7146 +/- 0.0211**.

**Why this differs from folder 01's 0.7802.** Their grid holds 320 configurations and a
trial draws 5, so their winner has a 1.55% chance of appearing per trial and 7.5% across
all 25 draws. It was drawn in none of the five trials, which is the 92.5% outcome. Its
validation score beats every configuration the search did select, so the search does not
reject it, it never sees it.

**Tree method: `hist` on GPU.** Not comparable with folder 01's `exact`; the offset is
0.0147 on MolE alone. Folders 02 and 04 share `hist`, so comparisons between rows are
sound.

**Cost:** 125 fits, about 35 GPU-minutes. Configurations with `subsample = 1.0` are
deterministic, so they are fitted once and the result counted five times.

**Setup, the same for every folder here**

1. `python -I kaggle/build_bundle.py` in the repository, which writes
   `kaggle/gpt_mole_bundle.zip`.
2. Upload that zip as a Kaggle Dataset, or as a New Version of the existing one.
3. Open this notebook on Kaggle, Input panel -> Add Input -> that dataset.
4. Settings -> Accelerator -> **GPU**. Internet on.
5. Save Version -> Save & Run All.

The run is resumable. If a session is cut short, attach this notebook's own output
(Input panel -> Add Input -> Notebook Output) and run it again; finished work is restored
and skipped, and only what is missing costs time.
