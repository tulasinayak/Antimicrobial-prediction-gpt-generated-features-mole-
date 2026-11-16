# 3. All methods with MolE's published hyperparameters

Folder 01's design applied to every representation in Table 1. No search: each row gets
MolE's selected configuration, so the hyperparameters are held constant and the only
thing that varies is the feature set.

    n_estimators = 1000, max_depth = 100, eta = 0.1, subsample = 1.0

**Nine rows:** MolE, RDKit descriptors, MolE + RDKit, and MolE + each of the six GPT
feature sets.

**Tree method: `exact`, CPU, no accelerator**, for the same reason as folder 01.

**Cost:** nine fits. MolE alone takes about 30 minutes and the wider feature sets longer,
so budget 6 to 10 CPU-hours. Kaggle allows 12 hours per CPU session and the run is
resumable, so if it does not finish, attach the output and run it again.

**What to expect.** Every fit is deterministic, so there is no standard deviation.
Interpreting the result needs one caveat: this configuration was chosen by tuning on MolE
features, so MolE competes with hyperparameters tuned for it while the GPT rows get
hyperparameters tuned for something else. It is a useful check on whether GPT features
help under their setup, not a neutral comparison under equal tuning.

**On reading small differences.** A paired comparison on this 120-compound test set has a
standard error of about 0.013 pooled PR-AUC, so differences below roughly 0.038 cannot be
told apart from zero. Several rows here sit within 0.02 of each other and should be read
as tied, not ordered.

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
