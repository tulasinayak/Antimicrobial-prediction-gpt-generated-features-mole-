# Kaggle runs

Six self-contained notebooks, one per folder. Each attaches the same dataset and writes
its own results folder, so they can be run in any order and in separate sessions.

| Folder | What it does | Tree method | Accelerator | Cost |
|---|---|---|---|---|
| `01_mole_published_config` | MolE with MolE's published hyperparameters, no search | `exact` | none (CPU) | ~30 min |
| `02_mole_tuning_protocol` | MolE under MolE's hyperparameter search, 5 trials | `hist` | GPU | ~35 min |
| `03_all_methods_published_config` | All nine representations on MolE's hyperparameters | `exact` | none (CPU) | 6-10 h |
| `04_all_methods_tuning_protocol` | All nine representations under MolE's search, 5 trials | `hist` | GPU | ~5 h |
| `05_gpt_only_tuning_protocol` | GPT features **alone**, no MolE embedding, under MolE's search | `hist` | GPU | ~75 min |
| `06_their_draws_exact` | All nine rows on MolE's **own five drawn configurations** | `exact` | none (CPU) | ~130 h, many sessions |

## Which pairs are comparable

**01, 03 and 06**, and **02, 04 and 05** together. Those share a tree method.

Folders 01 and 03 use `exact` trees, which XGBoost implements on CPU only, and which is
what MolE's xgboost 1.6.2 chose at this data size. Folders 02, 04 and 05 use `hist`,
because CUDA has no `exact`. The difference is not cosmetic: MolE's own configuration scores
0.7802 under `exact` and 0.7655 under `hist`. Reproducing the published 0.7798 needs
`exact`; running 1125 fits in a reasonable time needs the GPU, so `hist`.

Comparisons *within* a folder are always sound, since every row there shares one path.

## Expected results

| | Validation | Test (pooled) |
|---|---|---|
| Published (MolE paper) | 0.7010 | 0.7798 |
| 01, their configuration, `exact` | 0.7021 | 0.7802 |
| same configuration under `hist` | 0.6905 | 0.7655 |
| 02, their search, 5 trials | 0.6832 ± 0.0061 | 0.7146 ± 0.0211 |

The step from 0.7802 to 0.7146 is not a failure to reproduce. Their configuration
reproduces exactly when it is used. Their search does not find it: the grid holds 320
configurations, a trial draws 5, so the winner appears with probability 1.55% per trial
and 7.5% over all 25 draws. It appeared in none of the five trials, which is the 92.5%
outcome.

## Setup

Identical for all four:

1. In the repository, `python -I kaggle/build_bundle.py`, which writes
   `kaggle/gpt_mole_bundle.zip` with the data and the scripts.
2. Upload the zip as a Kaggle Dataset, or as a **New Version** of the existing one.
3. Open the notebook on Kaggle, Input panel → Add Input → that dataset.
4. Settings → Accelerator as listed in the table above. Internet on.
5. Save Version → Save & Run All.

After changing any script, rebuild the bundle and upload a new dataset version, then
**remove and re-add** the dataset in the Input panel so the newest version is used.
Notebook 04 checks for this and fails early with instructions if the attached bundle is
too old to know all nine rows.

Every notebook is resumable. If a session hits its limit, attach the notebook's own
output (Input panel → Add Input → Notebook Output) and run it again; finished work is
restored and skipped.

## Why folder 05 exists

Folders 02 and 04 always give the model MolE's 1000-dimensional embedding. Under MolE's
published configuration that embedding takes 79 to 82% of the total XGBoost gain while the
GPT block takes 1.35 to 3.18%, so a combined row's score is mostly a statement about MolE.
Folder 05 removes the embedding and searches the GPT features on their own, which is the
only way to measure what they contribute by themselves.

`gpt_only_gpt-5.2` has already been run under this exact protocol and scored test
0.6362 +/- 0.0145, against MolE's 0.7146. The notebook re-runs it as a check that the other
five rows can be trusted.

## Why folder 06 exists

Folders 02, 04 and 05 draw their own configurations and run `hist`, so they differ from
MolE in two ways at once. Folder 06 removes both: it uses the five configurations MolE's
search actually drew, taken from their committed `strain_performance.tsv.gz`, and runs
`exact` on CPU. Nothing is left to our sampling luck, and every representation is judged on
the configurations they used.

It is the most faithful run in the set and by far the most expensive, about 130 CPU-hours.
No row except `rdkit_only` fits in one 12-hour session, so its notebook takes a `CONFIGS`
list and is meant to be run several times per row. On a cluster the same work is about 374
core-hours, roughly 6 hours on 64 cores.

## Reading small differences

A paired comparison on the 120-compound test split has a standard error of about 0.013
pooled PR-AUC, so a difference below roughly 0.038 cannot be distinguished from zero.
Several rows in folders 03 and 04 sit inside that band and should be reported as tied
rather than ranked. `scripts/run_scaffold_cv.py` in the repository is the wider-test-set
alternative; a like-for-like test measured it at 1.88 times tighter, giving a threshold
of about 0.020.

## Shared helper

`kaggle_setup.py` holds the boilerplate all four notebooks need: locating the attached
bundle, copying it somewhere writable, restoring the `.gz` filenames Kaggle unpacks,
checking the inputs, restoring earlier results, and zipping the output. The notebooks
import it from the bundle itself before anything has been copied.
