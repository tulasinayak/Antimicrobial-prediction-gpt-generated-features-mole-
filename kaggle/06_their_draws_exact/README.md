# 6. MolE's own drawn configurations, with `exact` trees, on CPU

Folders 02, 04 and 05 search with our own sampled configurations under `hist`. This one
removes both of those deviations:

* **`--their_draws`** uses the five configurations MolE's search actually drew, read from
  their committed `data/02.model_training/strain_performance.tsv.gz`. `model_0` and
  `model_1` are the same draw, so it is four distinct configurations. Using them removes
  our sampling luck entirely and judges every representation on the configurations they
  used.
* **`--tree_method exact`** is what their xgboost 1.6.2 selected at this data size. Ours
  defaults to `hist`, which is worth 0.0147 on their published configuration (0.7802
  against 0.7655). CUDA has no `exact` implementation, which is why this notebook runs on
  **CPU with no accelerator**.

**The configurations**

| | n_estimators | max_depth | eta | subsample | Fits |
|---|---|---|---|---|---|
| `model_0` | 1000 | 100 | 0.1 | 0.5 | 5 |
| `model_1` | 1000 | 100 | 0.1 | 0.5 | 5 |
| `model_2` | 500 | 50 | 0.3 | 0.5 | 5 |
| `model_3` | 1000 | 100 | 0.1 | 1.0 | 1, deterministic |
| `model_4` | 30 | 50 | 0.05 | 0.8 | 5 |

Selection is theirs: the configuration with the best mean validation PR-AUC. For MolE that
should pick `model_3` and land near **0.7802**, which is the check that the whole path is
right before spending time on the other rows.

**One trial only.** Every trial would draw the same five configurations, so the script
forces one and says so. That means no standard deviation, exactly as in their paper, where
the selected `model_3` is deterministic and its five fits are bit-identical.

## This run does not fit in one session

A Kaggle session stops at 12 hours and a run killed partway saves nothing. No row except
`rdkit_only` finishes in one session, so **set `ROWS` and `CONFIGS` below for each session**
and keep every session comfortably under the limit. Estimated hours on Kaggle's 4 cores:

| Row | cfg 0 | cfg 1 | cfg 2 | cfg 3 | cfg 4 | Row total |
|---|---|---|---|---|---|---|
| `rdkit_only` | 0.8 | 0.8 | 0.4 | 0.2 | 0.0 | **2.1** |
| `mole_plus_gpt-5.2` | 4.6 | 4.6 | 2.4 | 0.9 | 0.1 | **12.7** |
| `mole_only` | 4.8 | 4.8 | 2.5 | 1.0 | 0.1 | **13.1** |
| `mole_plus_gpt-4o-mini` | 5.0 | 5.0 | 2.6 | 1.0 | 0.2 | **13.7** |
| `mole_plus_rdkit` | 5.3 | 5.3 | 2.8 | 1.1 | 0.2 | **14.5** |
| `mole_plus_gpt-4.1-mini` | 6.2 | 6.2 | 3.2 | 1.2 | 0.2 | **17.0** |
| `mole_plus_gpt-4.1` | 6.7 | 6.7 | 3.5 | 1.3 | 0.2 | **18.3** |
| `mole_plus_gpt-5.1` | 7.0 | 7.0 | 3.7 | 1.4 | 0.2 | **19.3** |
| `mole_plus_gpt-4o` | 7.1 | 7.1 | 3.7 | 1.4 | 0.2 | **19.5** |
| | | | | | | **130 h** |

A safe default for the MolE-sized rows is three sessions: `CONFIGS = "0"`, then `"1"`, then
`"2,3,4"`. `rdkit_only` runs in one session with all five.

Finished fits are skipped on resume, so attach the previous output and nothing is repeated.
The aggregate step prints what is still missing and writes the table only once a row's five
configurations are all complete.

## Setup

1. `python -I kaggle/build_bundle.py` in the repository, which writes
   `kaggle/gpt_mole_bundle.zip`.
2. Upload that zip as a Kaggle Dataset, or as a New Version of the existing one.
3. Open this notebook on Kaggle, Input panel -> Add Input -> that dataset.
4. Settings -> Accelerator -> **None**. `exact` is CPU-only, a GPU would be wasted.
5. From the second session onward, also Add Input -> Notebook Output -> this notebook's
   previous version, so finished fits are restored.
6. Edit `ROWS` and `CONFIGS` in cell 3, then Save Version -> Save & Run All.
