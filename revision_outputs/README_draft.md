# README draft, for review

This is a proposal, not the live README. It holds the three sections that change and the
list of corrections to the rest. `README.md` is untouched. Sections of the current README
that are not mentioned here stay exactly as they are: Quick start, Installation, Data,
Running the pipeline, Feature modes, Output files, Data flow, Navigating the repo, and
the Figure 7 walkthrough.

Three things are new:

1. **Repository layout**, rewritten so every file and folder says what it is and what it
   holds, with the revision work folded in rather than bolted on at the end.
2. **Credits and provenance**, a new section naming everything that comes from the MolE
   authors or the Maier screen, with citations and the upstream licence.
3. **Revision: one configuration, five scaffold splits**, the new headline result.

---

# 1. Repository layout (replaces the current section)

Seven top-level folders, each with one job.

| Folder | What lives here |
|---|---|
| `data/` | Inputs. Raw screen data, MolE embeddings, GPT-generated feature CSVs. |
| `notebooks/` | The feature-generation and training pipeline, as plain Python. |
| `analysis/` | Exploratory notebooks. Nothing in the paper depends on them. |
| `scripts/` | Command-line experiments. Every paper number comes from one of these. |
| `results/` | One folder per experiment, holding its raw CSVs. Never edited by hand. |
| `figures/` | Plots, as vector PDF and 300 dpi PNG. |
| `revision_outputs/` | The assembled write-ups, tables and the scripts that build them. |
| `kaggle/` | Notebooks for the runs that needed a GPU. |

```
GPT+Mole/
│
├── data/
│   ├── raw_data/                                    # inputs, mostly from upstream
│   │   ├── maier_scaffold_split.tsv                 # MolE's published Bemis-Murcko split
│   │   ├── maier_mole_representation_with_id.tsv.gz # MolE embeddings, 1000-dim, Maier cpds
│   │   ├── maier_chemdesc_representation.tsv        # RDKit descriptors, 98 columns
│   │   ├── graphBT_R1k_E8kl1e3_representation.tsv   # MolE embeddings for the MCE library
│   │   ├── prestwick_library_screened.tsv.gz        # compound metadata and SMILES
│   │   └── screen_results_info_SF3.xlsx             # the binary activity labels
│   ├── gpt_feature_generation/                      # guided GPT features, one CSV per model
│   └── gpt_generation_without_guidance/             # freeform GPT features, one CSV per model
│
├── notebooks/
│   ├── feature_generation.py     # calls the OpenAI API, writes the GPT feature CSVs
│   ├── build_train.py            # builds a feature matrix, trains XGBoost, writes AP-G scores
│   ├── explore_dataset.py        # early EDA, kept for the record
│   └── understand_dataset.py     # dataset statistics, kept for the record
│
├── scripts/
│   │   ── shared machinery, imported by the others ──
│   ├── reproduce_mole_original.py   # reproduces MolE's published 0.7797 under their protocol.
│   │                                #   Also the home of load_block, load_labels, get_split,
│   │                                #   metrics and device_kwargs, which every other script uses.
│   ├── run_mole_protocol_search.py  # MolE's full original search, repeated over trials.
│   │                                #   Defines ROWS (the representation of each table row)
│   │                                #   and SPACE (their 320-cell search space).
│   ├── run_scaffold_cv.py           # scaffold-grouped k-fold CV. Defines murcko_scaffolds.
│   │
│   │   ── the experiments behind the revised table ──
│   ├── run_fixed_grid.py            # exhaustive 24-cell grid, one deterministic fit per cell
│   ├── run_repeated_splits.py       # one configuration held fixed, the scaffold split varied
│   ├── run_fixed_config.py          # every row at MolE's published configuration, no search
│   ├── run_mole_method.py           # every row under MolE's recipe, with bootstrap CIs
│   ├── run_table1.py                # every Table 1 row under one protocol, several seeds
│   ├── aggregate_table1.py          # per-seed metrics from run_table1.py into one table
│   │
│   │   ── checks and analyses ──
│   ├── check_split_provenance.py    # verifies our split is the one MolE published
│   ├── check_seed_effect.py         # confirms the training seed now changes the fit
│   ├── match_table_rows.py          # maps every number in the paper back to its run
│   ├── importance_fixed_config.py   # feature importances at MolE's fixed configuration
│   ├── plot_feature_attribution.py  # where the model's gain comes from
│   ├── feature_overlap_matching.py  # cross-model vocabulary overlap, strict and lenient
│   ├── flatten_guided.py            # guided feature files into one flat CSV per model
│   └── ap_g_comparison.py           # external MIC correlation, MolE-only vs GPT-only vs both
│
├── results/                          # one folder per experiment, each holding raw CSVs
│   │   ── the revised protocol: one configuration, five scaffold splits ──
│   ├── repeated_splits_mole/                  # splits.csv: one row per split, config recorded
│   ├── repeated_splits_mole_plus_gpt-5.2/     #   the same for each representation
│   ├── repeated_splits_mole_plus_gpt-5.1/
│   ├── repeated_splits_mole_plus_gpt-4.1/
│   ├── repeated_splits_mole_plus_gpt-4.1-mini/
│   ├── repeated_splits_mole_plus_gpt-4o/
│   ├── repeated_splits_mole_plus_gpt-4o-mini/
│   ├── repeated_splits_mole_plus_rdkit/
│   ├── repeated_splits_rdkit_only/
│   │
│   │   ── hyperparameter search ──
│   ├── fixed_grid_mole/                       # fits.csv: all 24 cells, valid and test
│   ├── fixed_grid_mole_plus_gpt-5.2/
│   ├── fixed_grid_mole_plus_rdkit/
│   ├── fixed_grid_rdkit_only/
│   ├── finegrain_mole_eta0.05/                # the finer learning rates, five splits each
│   ├── finegrain_mole_eta0.15/
│   ├── finegrain_mole_plus_gpt-5.2_eta0.05/   #   and the same for 5.2, 5.1 and 4.1
│   ├── finegrain_mole_plus_gpt-5.1_eta0.05/
│   ├── finegrain_mole_plus_gpt-4.1_eta0.05/
│   ├── finegrain_mole_d80/                    # the depth checks, MolE's own split only
│   ├── finegrain_mole_d120/
│   ├── finegrain_mole_plus_gpt-5.2_d80/
│   ├── finegrain_mole_plus_gpt-5.1_d80/
│   │
│   │   ── earlier protocols, kept so the paper's history stays checkable ──
│   ├── table1_trials/                # 9 rows x 5 trials, our original protocol
│   ├── table1_trials_extra/          # GPT-only and guided rows, 18 rows x 5 trials
│   ├── mole_protocol_trials/         # MolE's full protocol, 500 fits
│   ├── mole_original_protocol/       # the 0.7797 reproduction
│   ├── mole_original_pinned/         # the same under MolE's pinned library versions
│   ├── mole_method_all_rows/         # every row at MolE's single configuration
│   ├── scaffold_cv_*/                # 5-fold scaffold CV, per representation
│   ├── cv_depth_*/, cv_random_*/     # CV sensitivity to depth and to the fold draw
│   │
│   │   ── the original pipeline's outputs ──
│   ├── guided/                       # per model, mole_plus_gpt/ and gpt_only/
│   ├── freeform/                     # per model, both modes in one folder
│   ├── baselines/                    # mole_only/ and rdkit_only/
│   ├── mechchem/                     # the MCE library extension and its AP-G scores
│   └── misc/                         # exploratory runs, nothing in the paper
│
├── figures/
│   ├── attribution/                  # where the gain comes from: 3 figures, PDF and PNG,
│   │                                 #   plus attribution_ranking.csv and attribution_stats.csv
│   ├── feature_overlap/              # Venn diagrams and the semantic mapping tables
│   ├── feature_analysis/             # per-model feature quality plots
│   ├── guided_model_analysis/        # per-model guided comparison plots
│   ├── freeform_comparison/          # cross-model freeform comparison
│   └── figure7_ap_g_vs_mic/          # AP-G against measured MIC, four panels
│
├── revision_outputs/                 # write-ups and the scripts that build them
│   ├── common_config_table.md        # the nine-row table, one configuration, five splits
│   ├── eta_matrix.md / .tex          # test PR-AUC at the three learning rates
│   ├── finegrain_all_rows.md         # the finer search, every row, with paired t values
│   ├── experiment_plan.md            # what was run and why, including the depth measurement
│   ├── results.md                    # the full revision write-up, all tasks
│   ├── tables.tex                    # paper-ready LaTeX tables
│   ├── sections/                     # per-task source files that assemble.py joins
│   ├── data/                         # every number behind the tables
│   ├── figures/                      # vector PDFs
│   └── scripts/
│       ├── common.py                 # shared paths, labels and helpers
│       ├── assemble.py               # joins sections/ into results.md and zips the folder
│       ├── make_common_config_table.py  # builds the nine-row table from the splits CSVs
│       ├── make_eta_matrix.py           # builds the learning-rate table, Markdown and LaTeX
│       ├── make_finegrain_table.py      # the finer search, all rows, depth and eta
│       ├── make_latex_table.py          # the nine-row table as booktabs LaTeX
│       ├── make_summary_table.py        # method, valid, test, compound-bootstrap SD
│       ├── make_tables.py               # writes tables.tex
│       ├── make_results_18.py           # results_18.md from whatever has finished
│       ├── run_row_pipeline.py          # one representation end to end: grid, then CV
│       ├── t1_per_trial.py              # per-trial values and paired tests between rows
│       ├── t2_overlap.py                # vocabulary overlap at three strictness levels
│       ├── t3_mic.py                    # external MIC check, with the gram split
│       ├── t4_importance.py             # gain importance for MolE + GPT-5.2
│       ├── t5_fidelity.py               # do GPT's numbers match their RDKit counterparts
│       ├── t6_figures.py                # figures in the two-column format
│       └── t7_attribution.py            # LaTeX for the two attribution tables
│
├── analysis/                         # exploratory notebooks, no paper number depends on them
├── kaggle/                           # bundle builder and the notebooks for GPU runs
├── FINDINGS.md                       # audit trail: every defect found and every check
├── REPRODUCIBILITY.md                # exact versions and the order to run things in
├── Dockerfile, requirements-lock.txt # the pinned environment
└── README.md
```

**One convention worth knowing.** Every `results/*/` CSV records the configuration in each
row, not just the score, so a results folder is self-describing and the table builders
refuse to mix configurations by accident. `make_common_config_table.py` asserts that every
fit it reads is at 1000 trees, depth 100, eta 0.1 and subsample 1.0, and stops if one is not.

---

# 2. Credits and provenance (new section)

This work builds directly on two published studies and reuses their data. Both are cited
in the paper; this section records exactly which files and which ideas came from where, so
that nothing of theirs is presented as ours.

## MolE

> Olayo-Alarcón, R., Amann, M., Rodríguez-Mier, P., Zimmermann, M., Müller, C. L., et al.
> **Pre-trained molecular representations enable antimicrobial discovery.**
> *Nature Communications* **16**, 3420 (2025).
> https://doi.org/10.1038/s41467-025-58804-4
>
> Code: https://github.com/rolayoalarcon/mole_antimicrobial_potential (MIT licence)

Taken from them and used unmodified:

| What | Where it sits here | Upstream source |
|---|---|---|
| Bemis-Murcko scaffold split | `data/raw_data/maier_scaffold_split.tsv` | `data/01.prepare_training_data/maier_scaffold_split.tsv.gz` |
| MolE embeddings for the Maier compounds | `data/raw_data/maier_mole_representation_with_id.tsv.gz` | their released representation |
| MolE embeddings for the MCE library | `data/raw_data/graphBT_R1k_E8kl1e3_representation.tsv` | their released representation |
| Published AP-G scores for MCE compounds | `results/mechchem/mole_mce_predictions.xlsx` | their results |
| Supplementary Table 10, MIC measurements | `results/mechchem/SupplementaryTable10.xlsx` | their supplement |

`scripts/check_split_provenance.py` downloads their split file and checks ours against it,
so the claim that we evaluate on the same split is verified rather than assumed.

Taken from them as method and reimplemented here:

- The **XGBoost training protocol**, including the random search over configurations and
  the use of validation PR-AUC for selection, follows `workflow/02.model_training.ipynb`.
  Their search space is also Supplementary Table 5 of the paper. It is reimplemented in
  `scripts/run_mole_protocol_search.py` as `SPACE`, 320 cells.
- The **published configuration** used throughout the revised table, 1000 trees,
  `max_depth` 100, `eta` 0.1, `subsample` 1.0, is theirs, not something we selected.
- The **AP-G score** definition and the comparison against measured MIC follow their
  Figure 5 and `workflow/03`.
- `scripts/reproduce_mole_original.py` exists to reproduce their published test PR-AUC of
  0.7797 before anything of ours is compared against it.

Our contribution on top of this is the GPT-generated descriptor blocks, the common
configuration protocol over five scaffold splits, and the analyses in `revision_outputs/`.

## The Maier screen

> Maier, L., Goemans, C. V., Wirbel, J., et al.
> **Unravelling the collateral damage of antibiotics on gut bacteria.**
> *Nature* **599**, 120-124 (2021). https://doi.org/10.1038/s41586-021-03986-2

The activity labels (`screen_results_info_SF3.xlsx`), the compound library
(`prestwick_library_screened.tsv.gz`) and the 40 bacterial strains all come from this
screen. We did not generate any experimental data.

## Other tools

RDKit for descriptors and Bemis-Murcko scaffolds, XGBoost for the classifier, scikit-learn
for the metrics. Versions are pinned in `requirements-lock.txt` and recorded in
`REPRODUCIBILITY.md`.

---

# 3. Revision: one configuration, five scaffold splits (new section)

Goes after Quick start, because it is now the headline result rather than an addendum.

The tables below supersede the single-split results. Two problems with the original
protocol prompted this. First, each method selected its own hyperparameters on validation,
so the rows were not comparable; measured against a common configuration, per-row selection
cost up to 0.068 test PR-AUC, because validation and test ranks across the 24-cell grid
correlate negatively, -0.20 for MolE and -0.43 for MolE + GPT-5.2. Second, a single
scaffold split cannot separate a difference between methods from the variation of the
split itself.

Every row below therefore uses MolE's published configuration, 1000 trees, `max_depth` 100,
`eta` 0.1, `subsample` 1.0 with the exact tree method, and is evaluated on five scaffold
splits: the split released with MolE plus four further splits of the same 957/120/120
shape, drawn so no Bemis-Murcko scaffold family is divided across train, validation and
test. All methods see the same five splits, so comparisons are paired. Because `subsample`
and `colsample_bytree` are 1.0, each fit is deterministic and the standard deviation is the
spread of the split alone, with no fit-to-fit noise.

| Method | GPT features | Val. PR-AUC | Test PR-AUC |
|---|---|---|---|
| MolE + GPT-4o-mini | 38 | 0.646 ± 0.049 | 0.756 ± 0.031 |
| MolE + GPT-4.1-mini | 123 | 0.649 ± 0.056 | 0.754 ± 0.030 |
| MolE + GPT-4o | 266 | 0.652 ± 0.046 | 0.750 ± 0.034 |
| MolE + GPT-5.2 | 218 | 0.639 ± 0.055 | 0.749 ± 0.039 |
| MolE + GPT-4.1 | 196 | 0.638 ± 0.078 | 0.749 ± 0.031 |
| MolE | 0 | 0.649 ± 0.053 | 0.748 ± 0.037 |
| MolE + RDKit | 0 | 0.647 ± 0.039 | 0.748 ± 0.027 |
| MolE + GPT-5.1 | 509 | 0.644 ± 0.070 | 0.726 ± 0.055 |
| RDKit descriptors | 0 | 0.592 ± 0.061 | 0.699 ± 0.051 |

Paired against MolE over the five splits, no representation differs significantly, RDKit
descriptors alone included. RDKit alone is the largest gap at -0.0487, t = -2.71,
p = 0.054, which falls just short: with five splits a paired t has four degrees of freedom,
so |t| must exceed 2.776 at the 5% level. It is the only comparison anywhere near the bar,
and it should be described as lower rather than as significantly lower.

## Hyperparameter search

A fixed 24-cell grid, `max_depth` [5, 10, 50, 100] by trees [100, 300, 1000] by
`eta` [0.05, 0.1] with `subsample` pinned at 1.0, confirms MolE's published setting for the
MolE baseline. All 24 cells are genuine cells of MolE's own 320-cell space.

A finer search around that setting changes nothing. Across MolE, MolE + GPT-5.2,
MolE + GPT-5.1 and MolE + GPT-4.1, eight paired comparisons of `eta` 0.05 and 0.15 against
0.1 give four positive and four negative differences averaging -0.0003, every |t| below 2.

Tree depth above roughly 55 has no effect at all. A depth-100 fit grows its deepest tree to
55 levels, so caps of 80 and 120 never bind, and fits at `max_depth` 80, 100 and 120 give
bit-identical models: test PR-AUC 0.7802476927958255 for MolE on its own split, with the
same holding for MolE + GPT-5.2 and MolE + GPT-5.1 at depth 80.

```bash
# the fixed 24-cell grid for one row, on MolE's own split
python -I scripts/run_fixed_grid.py --row mole_only

# one configuration over the five scaffold splits
python -I scripts/run_repeated_splits.py --row mole_plus_gpt-5.2 \
    --n_estimators 1000 --max_depth 100 --eta 0.1 --subsample 1.0 \
    --tree_method exact --device cpu \
    --output_dir results/repeated_splits_mole_plus_gpt-5.2

# rebuild the tables from the CSVs, so they cannot drift from the runs
python -I revision_outputs/scripts/make_common_config_table.py
python -I revision_outputs/scripts/make_eta_matrix.py
python -I revision_outputs/scripts/make_latex_table.py
```

One caveat applies to every row equally. The largest Bemis-Murcko scaffold family has 136
compounds, which cannot fit a 120-compound test set, so it is in the training set of all
five splits, MolE's own included. These are held-out scaffolds of ordinary size, not the
hardest ones.

---

# 4. Corrections to the existing text

Three things in the current README are wrong or stale.

1. **The MolE citation gives the wrong title.** The README currently says "Predicting
   antimicrobial activity of natural compounds using machine learning", *Nature
   Communications* (2025). The paper is **"Pre-trained molecular representations enable
   antimicrobial discovery", Nature Communications 16, 3420 (2025),
   doi:10.1038/s41467-025-58804-4**. This matters most of the three, since it is a
   miscitation of the work we build on.

2. **A duplicated table header.** In "Reproducing manuscript results", the line
   `| Result | File(s) / Notebook |` appears twice, at lines 628 and 629, so the table
   renders with a stray row.

3. **A stale project note.** "The scaffold split is fixed across all runs" is no longer
   true. It should say that MolE's published split is one of five, and that the other four
   are generated by `scripts/run_repeated_splits.py` from seeds 1 to 4.

The "Reproducing manuscript results" table also needs rows for the revised protocol:

(continued in section 5 below)

| Result | File(s) |
|---|---|
| **Revised main table** (one configuration, five splits) | `results/repeated_splits_*/splits.csv`, assembled by `revision_outputs/scripts/make_common_config_table.py` |
| **Hyperparameter grid** | `results/fixed_grid_*/fits.csv` |
| **Fine-grained search** | `results/finegrain_*/splits.csv`, assembled by `revision_outputs/scripts/make_eta_matrix.py` |
| **Feature attribution** | `figures/attribution/`, built by `scripts/plot_feature_attribution.py` |

---

# 5. Where to start (replaces the current Quick start)

Read this first if you have just cloned the repository.

**No API key is needed to reproduce anything in the paper.** Every GPT feature file is
committed under `data/`. The OpenAI key is only required if you want to regenerate those
features from scratch, which is step 5 below and is optional.

## 1. Environment

```bash
conda create -n gpt-mole python=3.10
conda activate gpt-mole
conda install -c conda-forge rdkit
pip install -r requirements.txt
```

For an exact match to the reported numbers use `requirements-lock.txt`, or the
`Dockerfile`. The MolE comparison runs under xgboost 1.6.2; see `REPRODUCIBILITY.md`.

## 2. Three data files

These are not in the repository and must be placed in `data/raw_data/`. All three come
from the Maier et al. supplement, see the Data section below for links.

```
prestwick_library_screened.tsv.gz        compound metadata and SMILES
maier_mole_representation_with_id.tsv.gz MolE embeddings
screen_results_info_SF3.xlsx             the binary activity labels
```

Check that the split you have is the one MolE published:

```bash
python -I scripts/check_split_provenance.py
```

## 3. Reproduce the main table

This is the headline result: nine representations at one configuration, five scaffold
splits. One row at a time:

```bash
python -I scripts/run_repeated_splits.py --row mole_only \
    --n_estimators 1000 --max_depth 100 --eta 0.1 --subsample 1.0 \
    --tree_method exact --device cpu \
    --output_dir results/repeated_splits_mole
```

Valid `--row` values are listed by `python -I scripts/run_repeated_splits.py --help`:
`mole_only`, `mole_plus_gpt-5.2`, `mole_plus_gpt-5.1`, `mole_plus_gpt-4.1`,
`mole_plus_gpt-4.1-mini`, `mole_plus_gpt-4o`, `mole_plus_gpt-4o-mini`, `mole_plus_rdkit`,
`rdkit_only`.

Then build the table from whatever has finished:

```bash
python -I revision_outputs/scripts/make_common_config_table.py   # Markdown
python -I revision_outputs/scripts/make_latex_table.py           # LaTeX
```

**Expect this to take time.** One fit at 1000 trees and depth 100 takes 30 to 60 minutes
on 8 CPU cores, depending on how many features the row has. Five splits per row and nine
rows is 45 fits, roughly 30 hours in total. Run one job at a time: two concurrent fits
oversubscribe the cores and make each 2 to 3 times slower, so nothing is gained.

Two things make this safe to interrupt. The runner appends to `splits.csv` after every
split and skips splits already recorded, so you can stop and restart without repeating
work. And every fit is deterministic, because `subsample` and `colsample_bytree` are 1.0,
so a repeated run reproduces the earlier number exactly rather than approximately.

## 4. Optional: the hyperparameter searches

The 24-cell grid, one deterministic fit per cell, on MolE's own split:

```bash
python -I scripts/run_fixed_grid.py --row mole_only
```

The finer search around the published setting. Depth needs no run, since a cap above
roughly 55 cannot bind, so only the learning rate varies:

```bash
python -I scripts/run_repeated_splits.py --row mole_only \
    --n_estimators 1000 --max_depth 100 --eta 0.05 --subsample 1.0 \
    --tree_method exact --device cpu \
    --output_dir results/finegrain_mole_eta0.05

python -I revision_outputs/scripts/make_eta_matrix.py
```

`revision_outputs/scripts/queue_finegrain_remaining.ps1` runs the rows that have not been
covered yet, cheapest first, skipping any already done.

## 5. Optional: regenerate the GPT features

Only this step needs an OpenAI key, and only if you are not using the committed CSVs.

```bash
export OPENAI_API_KEY="sk-..."        # Linux and macOS
$env:OPENAI_API_KEY="sk-..."          # Windows PowerShell

python -I notebooks/feature_generation.py --model gpt-5.2 --mode freeform
```

The key is read from the environment and is never written to a file. `.env` and `*.env`
are in `.gitignore`. Generation uses `temperature=0.0`, but the API is not guaranteed to
be deterministic across time, so regenerated features may differ slightly from the
committed ones and the committed CSVs remain the exact inputs behind the reported numbers.

## Which script do I want?

| I want to | Run |
|---|---|
| Reproduce the revised main table | `scripts/run_repeated_splits.py`, then `make_common_config_table.py` |
| Reproduce MolE's published 0.7797 | `scripts/reproduce_mole_original.py` |
| Search hyperparameters on one split | `scripts/run_fixed_grid.py` |
| Run MolE's own full search protocol | `scripts/run_mole_protocol_search.py` |
| Cross-validate over the whole screen | `scripts/run_scaffold_cv.py` |
| See where the model's gain comes from | `scripts/plot_feature_attribution.py` |
| Rebuild every table in the write-up | `revision_outputs/scripts/assemble.py` |
