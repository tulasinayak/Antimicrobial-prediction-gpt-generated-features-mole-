# GPT + MolE: LLM-Generated Molecular Features for Antimicrobial Activity Prediction
## Paper title: "Auditing GPT-Generated Molecular Features for Antimicrobial Prediction"
This repository investigates whether GPT-generated molecular feature vectors can improve
antimicrobial activity prediction when combined with learned embeddings (MolE) and
traditional RDKit descriptors.

We benchmark **seven GPT model variants** (gpt-4o, gpt-4.1, gpt-4.1-mini, gpt-4o-mini,
gpt-5.1, gpt-5.2, and gpt-4.1-mini-v2) across two feature-generation strategies:

- **Guided** — structured JSON schema with fixed feature names (original pipeline)
- **Freeform** — schema-free prompting; GPT decides the features autonomously, then a
  locked schema is inferred from the first compound and applied to all others

Models are evaluated on the Maier et al. gut microbiome screening dataset
(~1 200 compounds x 40 bacterial strains). A **Figure 7 reproduction** extends the
best-performing model (gpt-5.2 freeform) to the MCE chemical library
(3 287 compounds) and compares GPT-predicted Antimicrobial Potential G (AP-G)
scores against experimentally measured MIC values.

---

---

## Where to start

Read this first if you have just cloned the repository.

**No API key is needed to reproduce anything in the paper.** Every GPT feature file is
committed under `data/`. The OpenAI key is only required if you want to regenerate those
features from scratch, which is step 5 below and is optional.

### 1. Environment

```bash
conda create -n gpt-mole python=3.10
conda activate gpt-mole
conda install -c conda-forge rdkit
pip install -r requirements.txt
```

For an exact match to the reported numbers use `requirements-lock.txt`, or the
`Dockerfile`. The MolE comparison runs under xgboost 1.6.2; see `REPRODUCIBILITY.md`.

### 2. Three data files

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

### 3. Reproduce the main table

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

### 4. Optional: the hyperparameter searches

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

### 5. Optional: regenerate the GPT features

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

### Which script do I want?

| I want to | Run |
|---|---|
| Reproduce the revised main table | `scripts/run_repeated_splits.py`, then `make_common_config_table.py` |
| Reproduce MolE's published 0.7797 | `scripts/reproduce_mole_original.py` |
| Search hyperparameters on one split | `scripts/run_fixed_grid.py` |
| Run MolE's own full search protocol | `scripts/run_mole_protocol_search.py` |
| Cross-validate over the whole screen | `scripts/run_scaffold_cv.py` |
| See where the model's gain comes from | `scripts/plot_feature_attribution.py` |
| Rebuild every table in the write-up | `revision_outputs/scripts/assemble.py` |

---

## Revision: one configuration, five scaffold splits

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

### Hyperparameter search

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

---

## Repository layout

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

---

## Credits and provenance

This work builds directly on two published studies and reuses their data. Both are cited
in the paper; this section records exactly which files and which ideas came from where, so
that nothing of theirs is presented as ours.

### MolE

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

### The Maier screen

> Maier, L., Goemans, C. V., Wirbel, J., et al.
> **Unravelling the collateral damage of antibiotics on gut bacteria.**
> *Nature* **599**, 120-124 (2021). https://doi.org/10.1038/s41586-021-03986-2

The activity labels (`screen_results_info_SF3.xlsx`), the compound library
(`prestwick_library_screened.tsv.gz`) and the 40 bacterial strains all come from this
screen. We did not generate any experimental data.

### Other tools

RDKit for descriptors and Bemis-Murcko scaffolds, XGBoost for the classifier, scikit-learn
for the metrics. Versions are pinned in `requirements-lock.txt` and recorded in
`REPRODUCIBILITY.md`.

---

---

## Installation

### 1. Clone and create environment

```bash
git clone https://github.com/<your-username>/GPT+Mole.git
cd GPT+Mole

conda create -n gpt-mole python=3.10
conda activate gpt-mole
conda install -c conda-forge rdkit
pip install -r requirements.txt
```

### 2. Set your OpenAI API key

Required only if re-generating GPT features. Never hardcode the key in source files.

```bash
# Linux / macOS
export OPENAI_API_KEY="sk-..."

# Windows PowerShell
$env:OPENAI_API_KEY = "sk-..."
```

---

## Data

### Maier et al. dataset (main training data)

Three files must be placed in `data/raw_data/`:

| File | Description | Source |
|---|---|---|
| `prestwick_library_screened.tsv.gz` | Prestwick compound library + SMILES | Maier et al. supplementary |
| `maier_mole_representation_with_id.tsv.gz` | Pre-computed MolE embeddings | Maier et al. supplementary |
| `screen_results_info_SF3.xlsx` | Binary antimicrobial activity labels (p-value matrix) | Maier et al. SF3 |

> Maier, L. et al. "Unravelling the collateral damage of antibiotics on gut bacteria."
> *Nature* 599, 120-124 (2021). https://doi.org/10.1038/s41586-021-03986-2

**Important:** `prestwick_library_screened.tsv.gz` is a compound metadata file (SMILES,
molecular weight, ATC codes, etc.). Always pass `screen_results_info_SF3.xlsx` as `--sf3`
— it is the binary activity label matrix.

### MCE chemical library (Figure 7 extension)

Already committed in the cloned repo:

| File | Description |
|---|---|
| `results/mechchem/SupplementaryTable10.xlsx` | ST10 from Olayo-Alarcon et al. — MIC data + AP-G scores |
| `data/raw_data/graphBT_R1k_E8kl1e3_representation.tsv` | MolE GNN embeddings for MCE library (1000-dim, 3286 cpds) |

Excluded by `.gitignore` — place in `results/mechchem/` before running the MCE pipeline:

| File | Description |
|---|---|
| `chemical_library_cleaned.tsv` | 3287 MCE compounds with `ProductName` + `rdkit_no_salt` SMILES |
| `chemical_library_fig5_compounds.tsv` | Subset of ~39 Fig. 5 compounds with MIC data |

> Olayo-Alarcón, R. et al. "Pre-trained molecular representations enable antimicrobial
> discovery." *Nature Communications* **16**, 3420 (2025).
> https://doi.org/10.1038/s41467-025-58804-4

---

## Running the pipeline

### Guided-feature pipeline (original)

#### Step 1 — Generate guided GPT features *(optional)*

```bash
python notebooks/feature_generation.py --model_name gpt-4.1
```

Repeat for each model (`gpt-4o`, `gpt-4.1-mini`, `gpt-4o-mini`, `gpt-5.1`, `gpt-5.2`).
Output: `data/gpt_feature_generation/gpt_features_*_<model>_unified.csv`

#### Step 2 — Train XGBoost (guided) *(optional)*

```bash
# MolE + GPT features
python notebooks/build_train.py \
    --sf3                data/raw_data/screen_results_info_SF3.xlsx \
    --gpt_features       data/gpt_feature_generation/gpt_features_4o_gpt-5.2_unified.csv \
    --mole_mode          load \
    --mole_tsv           data/raw_data/maier_mole_representation_with_id.tsv.gz \
    --prestwick_screened data/raw_data/prestwick_library_screened.tsv.gz \
    --exact_split        data/raw_data/maier_scaffold_split.tsv \
    --feature_mode       mole_plus_gpt \
    --output_dir         results/guided/gpt-5.2/mole_plus_gpt

# GPT-only
python notebooks/build_train.py \
    --sf3                data/raw_data/screen_results_info_SF3.xlsx \
    --gpt_features       data/gpt_feature_generation/gpt_features_4o_gpt-5.2_unified.csv \
    --prestwick_screened data/raw_data/prestwick_library_screened.tsv.gz \
    --exact_split        data/raw_data/maier_scaffold_split.tsv \
    --feature_mode       gpt_only \
    --output_dir         results/guided/gpt-5.2/gpt_only

# RDKit-only baseline
python notebooks/build_train.py \
    --sf3                data/raw_data/screen_results_info_SF3.xlsx \
    --gpt_features       data/raw_data/maier_chemdesc_representation.tsv \
    --prestwick_screened data/raw_data/prestwick_library_screened.tsv.gz \
    --exact_split        data/raw_data/maier_scaffold_split.tsv \
    --feature_mode       chemdesc_only \
    --output_dir         results/baselines/rdkit_only
```

#### Step 3 — GPT feature quality analysis

```bash
jupyter notebook analysis/feature_matrix.ipynb
```

Produces self-correlation heatmaps, cross-correlation with RDKit, clustered heatmaps,
molecular weight scatter, and feature novelty bar charts per model.
Plots saved to `figures/feature_analysis/<model>/`.

#### Step 4 — Final model comparison

```bash
jupyter notebook analysis/final_analysis.ipynb
```

Loops over all model variants, reads importance rankings from `results/freeform/model_importance/`,
and generates comparison plots saved to `figures/guided_model_analysis/<model>/`.

---

### Freeform-feature pipeline (new)

In the freeform pipeline, GPT receives only a SMILES string and a blank-slate prompt.
It autonomously decides which molecular properties to report. The feature schema is
inferred from the first compound's response and locked for all subsequent compounds,
ensuring a consistent feature matrix.

#### Step 1 — Generate freeform GPT features *(optional)*

`feature_generation.py` now accepts three additional arguments:

| Argument | Default | Purpose |
|---|---|---|
| `--input_file` | Prestwick TSV | Path to any compound TSV/CSV |
| `--id_column` | `prestwick_ID` | Column containing compound identifiers |
| `--lock_schema_from` | None | Path to an existing freeform CSV; its columns become the locked schema for all new compounds |

```bash
# Generate freeform features for the Maier/Prestwick dataset
python notebooks/feature_generation.py \
    --mode       freeform \
    --model_name gpt-5.2

# Generate freeform features for a new compound library using the locked schema
# from an existing freeform CSV (ensures identical columns)
python notebooks/feature_generation.py \
    --mode            freeform \
    --model_name      gpt-5.2 \
    --input_file      results/mechchem/chemical_library_cleaned.tsv \
    --id_column       ProductName \
    --lock_schema_from data/gpt_generation_without_guidance/gpt_features5_gpt-5.2_freeform.csv
```

Output goes to `data/gpt_generation_without_guidance/gpt_features*_<model>_freeform.csv`.

#### Step 2 — Train XGBoost (freeform) *(optional)*

```bash
# mole_plus_gpt
python notebooks/build_train.py \
    --sf3                data/raw_data/screen_results_info_SF3.xlsx \
    --gpt_features       data/gpt_generation_without_guidance/gpt_features5_gpt-5.2_freeform.csv \
    --mole_mode          load \
    --mole_tsv           data/raw_data/maier_mole_representation_with_id.tsv.gz \
    --prestwick_screened data/raw_data/prestwick_library_screened.tsv.gz \
    --exact_split        data/raw_data/maier_scaffold_split.tsv \
    --feature_mode       mole_plus_gpt \
    --output_dir         results/freeform/gpt-5.2

# gpt_only
python notebooks/build_train.py \
    --sf3                data/raw_data/screen_results_info_SF3.xlsx \
    --gpt_features       data/gpt_generation_without_guidance/gpt_features5_gpt-5.2_freeform.csv \
    --prestwick_screened data/raw_data/prestwick_library_screened.tsv.gz \
    --exact_split        data/raw_data/maier_scaffold_split.tsv \
    --feature_mode       gpt_only \
    --output_dir         results/freeform/gpt-5.2
```

Run the same commands for all six freeform CSVs in `data/gpt_generation_without_guidance/`.

#### Step 3 — Freeform EDA notebook

Each model has a dedicated EDA notebook (`freeform_xgboost_prep_gpt52.ipynb`, etc.)
that produces:

- **Cross-correlation heatmap** (`c-crosscorr`): GPT freeform features vs RDKit descriptors
  (Spearman). Top GPT features (by XGBoost gain from the mole_plus_gpt model) are
  highlighted in red — red axhspan bands + bold red tick labels.
- **Self-correlation heatmap** (`c-selfcorr`): Spearman correlations among GPT features.
  Top features highlighted in red on both axes (axhspan rows + axvspan columns).
- XGBoost feature importance bar charts for both `gpt_only` and `mole_plus_gpt` modes.

Top features are loaded from `results/freeform/gpt-5.2/top_gpt_features_mole_plus_gpt.csv`.

```bash
jupyter notebook analysis/freeform_xgboost_prep_gpt52.ipynb
```

---

### MCE library extension — Figure 7

#### Step 1 — MCE EDA

```bash
jupyter notebook analysis/mechchem_eda.ipynb
```

Explores the 3287-compound MCE library: SMILES coverage, overlap with ST10,
distribution of Research Area / Target, and the ~39 Figure 7 compounds (those with
MIC data and MolE predictions in ST10).

#### Step 2 — Generate GPT features for Figure 7 compounds *(optional)*

```bash
python notebooks/feature_generation.py \
    --mode             freeform \
    --model_name       gpt-5.2 \
    --input_file       results/mechchem/chemical_library_fig5_compounds.tsv \
    --id_column        ProductName \
    --lock_schema_from data/gpt_generation_without_guidance/gpt_features5_gpt-5.2_freeform.csv
```

Output: `results/mechchem/gpt_features_chemical_library_fig5_compounds_gpt-5.2_freeform.csv`

#### Step 3 — Compute AP-G scores *(optional)*

`build_train.py` now exposes a `compute_ap_scores()` function. After training, pass
`--ap_score_compounds` to score a new compound library with the saved model:

```bash
python notebooks/build_train.py \
    --sf3                data/raw_data/screen_results_info_SF3.xlsx \
    --gpt_features       data/gpt_generation_without_guidance/gpt_features5_gpt-5.2_freeform.csv \
    --mole_mode          load \
    --mole_tsv           data/raw_data/maier_mole_representation_with_id.tsv.gz \
    --prestwick_screened data/raw_data/prestwick_library_screened.tsv.gz \
    --exact_split        data/raw_data/maier_scaffold_split.tsv \
    --feature_mode       mole_plus_gpt \
    --output_dir         results/freeform/gpt-5.2 \
    --ap_score_compounds results/mechchem/gpt_features_chemical_library_fig5_compounds_gpt-5.2_freeform.csv \
    --ap_score_id_col    ProductName \
    --ap_score_output    results/mechchem/ap_scores_gpt52.csv
```

AP-G formula: `AP-G = mean(log(p_strain + ε))` = log of geometric mean across all 40 strains.
Output `ap_scores_gpt52.csv` has columns `ProductName`, `ap_score_gpt`.

#### Step 4 — Figure 7

```bash
jupyter notebook analysis/AP_VS_MIC_MCE.ipynb
```

- **Step 1** (verification): plots AP-G vs log2(MIC) using original MolE scores from ST10.
  Expected: Spearman ρ ≈ −0.493, p ≈ 0.0009.
- **Step 2**: replaces MolE scores with GPT-5.2 model AP-G scores and generates the
  comparison figure. Side-by-side statistics are printed to the notebook.

---

## Feature modes in `build_train.py`

| `--feature_mode` | Feature blocks used |
|---|---|
| `mole_plus_gpt` | MolE embeddings (935-dim) + GPT features |
| `mole_only` | MolE embeddings only |
| `chemdesc_only` | RDKit/ChemDesc descriptors only |
| `gpt_only` | GPT features only |

---

## Output files from `build_train.py`

Each `--output_dir` will contain (suffix = `_<feature_mode>`):

| File | Description |
|---|---|
| `per_strain_metrics_*.csv` | AUC-ROC, AUC-PR, MCC, F1 per strain |
| `paper_style_predictions_*.csv` | Predicted scores in Maier-paper format |
| `test_predictions_*.csv` | Raw test-set predictions |
| `top_gpt_features_*.csv` | Top GPT features by XGBoost gain |
| `xgb_model_*.pkl` | Saved XGBoost pipeline (preproc + booster + threshold) |

When `--ap_score_compounds` is provided, an additional file is written to
`--ap_score_output` (default: `<output_dir>/ap_scores.csv`):

| File | Description |
|---|---|
| `ap_scores_gpt52.csv` | `ProductName`, `ap_score_gpt` for the new compound library |

---

## Data flow

```
OpenAI API
    |
    v
notebooks/feature_generation.py
    |  guided  -> data/gpt_feature_generation/gpt_features_*_unified.csv
    |  freeform -> data/gpt_generation_without_guidance/gpt_features*_freeform.csv
    v
notebooks/build_train.py
    |  reads  GPT CSV + data/raw_data/ (MolE TSV, SF3 labels, scaffold split)
    |  writes results/<run>/per_strain_metrics_*.csv
    |          results/<run>/top_gpt_features_*.csv
    |          results/<run>/xgb_model_*.pkl
    |  (optional) writes results/mechchem/ap_scores_gpt52.csv
    v
analysis/freeform_xgboost_prep_gpt52.ipynb        <- freeform EDA + heatmaps
analysis/freeform_feature_overlap_analysis.ipynb  <- Venn diagrams, semantic mapping
analysis/final_analysis.ipynb                     <- guided model comparison
    |
    v
analysis/mechchem_eda.ipynb                  <- MCE library overview
    |
    v
analysis/AP_VS_MIC_MCE.ipynb                 <- AP-G vs MIC scatter (Figure 7)
    |  fig5_original.png      (MolE baseline,      rho=-0.493)
    |  fig5_gpt_scores.png    (MolE+GPT-5.2 XGB,  rho=-0.480)
    |  fig5_gpt_only_scores.png (GPT-5.2 only XGB, rho=-0.338)
    |  fig5_comparison.png    (side-by-side)
    v
figures/figure7_ap_g_vs_mic/
```

---

## Navigating the repo

| What you want | Where to look |
|---|---|
| Understand the project | This README + `analysis/final_analysis.ipynb` |
| See freeform GPT feature structure | `data/gpt_generation_without_guidance/*.csv` |
| Understand freeform EDA plots | `analysis/freeform_xgboost_prep_gpt52.ipynb` |
| Re-run training for one freeform model | `notebooks/build_train.py` — see Freeform Step 2 |
| Generate features for a new library | `feature_generation.py --lock_schema_from <existing_csv>` |
| Compute AP-G scores for new compounds | `build_train.py --ap_score_compounds <gpt_csv>` |
| Reproduce Figure 7 (AP-G vs MIC) | `analysis/AP_VS_MIC_MCE.ipynb` |
| Feature overlap Venn diagrams & tables | `analysis/freeform_feature_overlap_analysis.ipynb` |
| Add a new GPT model variant | Run `feature_generation.py --model_name <new-model>`, add to `MODEL_CONFIGS` in `final_analysis.ipynb` |
| **What the review changed** | [`FINDINGS.md`](FINDINGS.md) |
| **Revision write-up and tables** | [`revision_outputs/results.md`](revision_outputs/results.md), [`tables.tex`](revision_outputs/tables.tex) |
| **Re-run Table 1 over N trials** | `python scripts/run_table1.py --trials 0,1,2,3,4` |
| **Reproduce MolE's published 0.7797** | `python scripts/reproduce_mole_original.py` |
| **Run MolE's original protocol** | `python scripts/run_mole_protocol_search.py` |
| **Run the long jobs on a free GPU** | `kaggle/` — build the bundle, then the notebooks |

---

## Figure 7 — AP-G vs log₂(MIC) for MCE library compounds

All four figures are saved in `figures/figure7_ap_g_vs_mic/`.

### fig5_original.png — MolE baseline (paper reproduction)

Reproduces Figure 5 from Olayo-Alarcon et al. (2025) using the original MolE model's
per-compound AP-G scores from ST10. Serves as the ground-truth reference.

- **Spearman ρ = −0.493**, p = 0.0009, slope = −0.329 (p = 0.0025)
- 42 compounds with MIC ≤ 128 µg/mL (Gram-positive and Gram-negative combined)
- Confirms that higher AP-G (less negative) correlates with lower MIC (more active)

---

### fig5_gpt_scores.png — MolE + GPT-5.2 freeform XGBoost

AP-G scores computed by the **MolE + GPT-5.2 freeform** XGBoost model trained on the
Maier et al. Prestwick dataset, then applied to the 29 MCE Fig. 7 compounds.

- MolE embeddings sourced from `data/raw_data/graphBT_R1k_E8kl1e3_representation.tsv`
  (all 29 compounds present; indexed by HY catalog number, bridged to `ProductName`
  via `SupplementaryTable10.xlsx`)
- GPT features from `results/mechchem/gpt_features_chemical_library_fig5_compounds_gpt-5.2_freeform.csv`
- **AP-G formula**: log of geometric mean = `mean(log(p_strain))` across 40 strains
- **Spearman ρ = −0.480**, p = 0.0023, slope = −0.200 (p = 0.0029)
- 38 compounds matched (29 GPT-scored × overlap with MIC data in ST10)

This model achieves correlation nearly as strong as the original MolE paper, demonstrating
that GPT-generated freeform features complement MolE embeddings effectively.

---

### fig5_gpt_only_scores.png — GPT-5.2 freeform only XGBoost

AP-G scores from the **GPT-5.2 freeform only** XGBoost model (no MolE embeddings).
Uses only the 23 GPT-generated physicochemical descriptors.

- **Spearman ρ = −0.338**, p = 0.0377, slope = −0.152 (p = 0.0530)
- 38 compounds matched
- Weaker correlation than MolE+GPT, but statistically significant (p < 0.05),
  confirming that GPT features alone carry meaningful antimicrobial signal

---

### fig5_comparison.png — Side-by-side: MolE+GPT vs GPT-only

Two-panel comparison of the two GPT-5.2 XGBoost models on the same 38 compounds.
Blue dots = Gram-positive; yellow dots = Gram-negative. Pink regression line with
95 % confidence band.

| Model | Spearman ρ | p-value | Slope |
|---|---|---|---|
| MolE-XGB (paper) | −0.493 | 0.0009 | −0.329 |
| MolE + GPT-5.2 XGB | −0.480 | 0.0023 | −0.200 |
| GPT-5.2 only XGB | −0.338 | 0.0377 | −0.152 |

Adding GPT-5.2 freeform features to MolE embeddings reproduces the original paper's
correlation (ρ = −0.480 vs −0.493) while GPT features alone still yield a significant
negative association (ρ = −0.338).

> **Note on AP-G formula**: AP-G is defined as the log of the geometric mean of
> per-strain predicted probabilities across all 40 gut bacterial strains:
> `AP-G = mean(log(p_strain + ε))`. This equals `log(geometric_mean(p_strain))` and
> is more sensitive to near-zero per-strain predictions than the arithmetic-mean variant
> `log(mean(p_strain))`.

---

---

## Reproducing manuscript results

| Result | File(s) / Notebook |
|---|---|
| **Table 1** (guided GPT models) | `results/guided/gpt-*/mole_plus_gpt/per_strain_metrics_mole_plus_gpt.csv` |
| **Table 3** (freeform GPT models) | `results/freeform/gpt-*/per_strain_metrics_mole_plus_gpt.csv` |
| **Figure 3** (feature overlap, Venn diagrams) | `analysis/freeform_feature_overlap_analysis.ipynb` |
| **Figure 7** (AP-G vs MIC, MCE library) | `analysis/AP_VS_MIC_MCE.ipynb` + `results/mechchem/ap_scores_gpt52.csv` |
| Multi-trial re-runs | `results/table1_trials/`, `results/table1_trials_extra/` |
| MolE's original protocol | `results/mole_protocol_trials/` |
| **Revised main table** (one configuration, five splits) | `results/repeated_splits_*/splits.csv`, assembled by `revision_outputs/scripts/make_common_config_table.py` |
| **Hyperparameter grid** | `results/fixed_grid_*/fits.csv` |
| **Fine-grained search** | `results/finegrain_*/splits.csv`, assembled by `revision_outputs/scripts/make_eta_matrix.py` |
| **Feature attribution** | `figures/attribution/`, built by `scripts/plot_feature_attribution.py` |

> All results use the scaffold-held-out split in `data/raw_data/maier_scaffold_split.tsv` (120 test compounds).
> A trial is one complete run of the pipeline: the hyperparameter search, selection on validation
> PR-AUC, and a single test evaluation. `scripts/run_table1.py --trials 0,1,2,3,4` repeats it with
> seeds 0-4; all rows within a trial share the sampled configurations, so comparisons are paired.
> API calls used `temperature=0.0` — no tools, retrieval, or external databases were enabled.

---

---

## Project notes

- MolE's published scaffold split (`data/raw_data/maier_scaffold_split.tsv`) is one of the five splits used
  for the revised table. The other four are generated from seeds 1 to 4 by
  `scripts/run_repeated_splits.py`; the earlier single-split results use the published split alone.
- GPT feature generation uses `temperature=0.0` (deterministic). Pre-generated CSVs are
  the exact inputs used for reported results.
- `prestwick_library_screened.tsv.gz` is compound metadata only. The binary activity
  labels are in `screen_results_info_SF3.xlsx` — always use that as `--sf3`.
- Large files (`.gz`, `.pkl`, intermediate CSVs) are excluded from git.
- The OpenAI API key must be set via the `OPENAI_API_KEY` environment variable and
  must never be hardcoded in source files.
