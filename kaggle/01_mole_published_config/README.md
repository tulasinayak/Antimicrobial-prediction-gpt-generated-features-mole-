# 1. MolE reproduced with the published hyperparameters

One model, no search. MolE's own selected configuration, trained on MolE's committed
957/120/120 scaffold split, to check that the published numbers reproduce.

    n_estimators = 1000, max_depth = 100, eta = 0.1, subsample = 1.0

**Expected:** validation 0.7021 and test 0.7802 pooled PR-AUC, against the published
0.7010 and 0.7798, with correlation 0.998 against MolE's released per-pair
probabilities.

**Tree method: `exact`, so this runs on CPU with no accelerator.** XGBoost has no CUDA
implementation of `exact`, and the tree method matters here: the same configuration
scores 0.7655 under `hist` instead of 0.7802. Reproducing the published number requires
`exact`.

**Cost:** one fit, about 30 CPU-minutes.

**Note on the standard deviation:** this configuration sets `subsample = 1.0` and leaves
`colsample_bytree` at its default 1.0, so nothing in the fit is random and repeated runs
return bit-identical numbers. There is no standard deviation to report, and reporting
0.0000 would suggest a measurement where there is none.

**Setup, the same for every folder here**

1. `python -I kaggle/build_bundle.py` in the repository, which writes
   `kaggle/gpt_mole_bundle.zip`.
2. Upload that zip as a Kaggle Dataset, or as a New Version of the existing one.
3. Open this notebook on Kaggle, Input panel -> Add Input -> that dataset.
4. Settings -> Accelerator -> **None (CPU)**. Internet on.
5. Save Version -> Save & Run All.

The run is resumable. If a session is cut short, attach this notebook's own output
(Input panel -> Add Input -> Notebook Output) and run it again; finished work is restored
and skipped, and only what is missing costs time.
