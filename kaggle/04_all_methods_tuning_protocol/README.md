# 4. All methods under their hyperparameter tuning protocol

Folder 02's design applied to every representation in Table 1. Each row is searched and
selected independently, so every row gets the same tuning budget rather than MolE's
answer.

Within a trial all rows draw the **same** five configurations, so the rows are paired and
the differences between them can be tested per trial.

**Nine rows, in this order:** MolE first as the reference, then RDKit, then the
combinations. If a session is cut short the finished rows still make a usable paired
comparison.

**Expected:** MolE 0.7146 +/- 0.0211 and MolE + GPT-5.2 0.7361 +/- 0.0291, the best of
the nine. MolE + GPT-5.2 beats RDKit in all five trials, +0.0282, paired t p = 0.0069.
Nothing beats MolE significantly.

**Tree method: `hist` on GPU**, the same path as folder 02, so these two folders are
comparable with each other and neither is directly comparable with folders 01 and 03.

**Cost:** 1125 fits, about 5 GPU-hours, inside one Kaggle session and the weekly quota.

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
