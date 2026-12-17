# A fixed experiment budget

Written in answer to Sebastian's two points. The aim is a plan with a number of fits that
is known before we start, and that does not grow if a result looks surprising.

## B. Where Table 1's standard deviations came from

Table 1 reports mean per-strain AP plus or minus a standard deviation "over five search
trials (seeds 0-4) on one scaffold split". His suspicion is right, and it is worse than a
single confound: the number mixes **two** sources of noise.

Each trial k re-runs the whole pipeline with the sampler seeded by k, drawing 5
configurations from

    eta {0.1, 0.05, 0.03} x max_depth {5, 8, 10} x subsample {0.5, 0.8, 1.0}
    x colsample_bytree {0.5, 0.8, 1.0} x min_child_weight {1, 5} x gamma {0.0, 0.1}

324 configurations in all, selecting on mean validation macro-AUPRC, then refitting the
winner **with training seed k**. So between any two trials both the selected configuration
and the fit seed change.

**Source 1, selection.** Across the nine rows, each selected 4 or 5 distinct
configurations in 5 trials. For MolE: depth 8, 5, 8, 10, 5 and eta 0.05, 0.05, 0.05, 0.10,
0.10, with assorted subsample, colsample, min_child_weight and gamma.

**Source 2, the fit seed.** Most selected configurations have `subsample < 1`, so the fit
is stochastic. For MolE that is 4 of 5 trials.

Three rows happen to supply a clean natural experiment, where two trials selected the
*identical* configuration and so differ only in the training seed:

| Row | Trials | Same configuration, two APs | Spread | Reported SD |
|---|---|---|---|---|
| `mole_only` | 0, 2 | 0.6842, 0.7093 | **0.0250** | 0.0234 |
| `mole_plus_gpt-4o` | 0, 2 | 0.6988, 0.6865 | 0.0123 | 0.0075 |
| `mole_plus_gpt-5.2` | 0, 2 | 0.7263, 0.7192 | 0.0071 | 0.0164 |

For MolE, two runs of the same configuration differ by 0.0250, which is **larger than the
0.0234 standard deviation reported for that row**. The reported error bar can be produced
in full by the training seed alone, without any hyperparameter changing.

So the quantity is not a property of the representation. It should be dropped.

All nine reported SDs were reproduced exactly from
`results/table1_trials/trial_*/<row>/summary_metrics_*.json`, so this is the right run and
not a lookalike.

### A separate problem Table 1 has

Its search space is not MolE's and does not contain MolE's configuration. `max_depth` caps
at **10**, where MolE's winner is 100, and `n_estimators` is not searched at all: every fit
runs up to 3000 rounds with early stopping at 300, where MolE used a fixed count and no
early stopping. Trees are `hist` with `max_bin = 512`. That is four deviations beyond the
ones already catalogued, and it is a second reason to move to the fixed grid below, which
does contain their configuration.

## A. The fixed grid

Adopt it. The grid

| Parameter | Values |
|---|---|
| `max_depth` | 5, 10, 50, 100 |
| `n_estimators` | 100, 300, 1000 |
| `eta` | 0.05, 0.1 |

is 24 configurations and contains MolE's published winner, 1000 / 100 / 0.1, which is the
configuration our 25 random draws never produced.

**The most valuable thing in this proposal is the parameter it leaves out.** Dropping
`subsample` means fixing it at 1.0, and with `colsample_bytree` also at its default 1.0,
xgboost consults no random number generator at all. Every fit becomes deterministic and
bit-reproducible. Three consequences:

1. **One fit per configuration, not five.** 24 fits per method instead of 120. This is
   where the cost saving comes from, not from the smaller grid.
2. **B stops being a question.** There is no within-configuration variance left to
   mis-report, because it is zero by construction and we can say so.
3. Nothing is given up, since MolE's own winner sits at `subsample = 1.0`.

Confirmed by measurement: their published configuration refits bit-identically across
xgboost 1.6.2 and 3.2.0, all 4800 test predictions equal to the last bit.

### Two notes on the values

**`eta = 1` is rightly gone.** It was in MolE's grid, and a learning rate of 1 with 1000
trees is not a setting anyone would choose.

**`max_depth` 50 and 100 are genuinely different, measured.** The hope was that trees
stop on purity well before depth 50, which would make the two deepest settings identical
and cut six redundant configurations out of the grid. They do not. Fitting MolE's
representation at `max_depth = 100` and reading the depth of every leaf back out of the
booster:

    max_depth = 100   depth reached: max 55, mean 41.0, median 41
    max_depth =  50   depth reached: max 50, mean 40.8, median 42

So `max_depth = 50` does bind, on the trees that would otherwise run to 51 through 55, and
the two settings give different models. **Keep all four depths.** The grid stays at 24
configurations and stage 1 stays at 35 h.

The cap bites gently, though: capping at 50 moves the mean depth only from 41.0 to 40.8.
The two settings are different models but should score very closely, so if the grid ever
has to be cut, these two are still the place to cut it.

Worth noticing in passing: a median depth of 41 means MolE's published configuration grows
very large trees, which is unusual and bears on why `exact` and `hist` differ by as much as
0.0147 on it. A `hist` split is restricted to bin edges, and that restriction compounds
over 41 levels.

### The honest limitation

Fixing the grid does not remove selection noise, and in one respect it increases it.
Validation PR-AUC has a standard error of about 0.0160 per configuration on this split,
while the gap between the best and second-best configuration averaged 0.0067. Picking the
maximum of 24 noisy estimates overfits the validation set more than picking the maximum
of 5. The protections are that every method sees the identical grid, so the bias is
common to all of them, and that the error bars come from stage 2 rather than from the
selector.

## B, continued. Where the error bars should come from

His instinct is right. The variance should come from re-evaluating a fixed, already
selected configuration, not from re-running the selection.

One refinement. Instead of five random scaffold splits, use **scaffold-grouped 5-fold
cross-validation**, which costs the same five fits per method and is strictly better:

* Every one of the 1197 compounds gets an out-of-fold prediction, instead of five
  overlapping 120-compound test sets.
* No Bemis-Murcko scaffold appears in both train and test, so the scaffold discipline of
  the original split is kept.
* The folds are built by packing scaffold groups largest-first into the smallest fold,
  which is deterministic and needs no seed, so there is nothing to tune.
* Measured against the single split at a cheap configuration, it tightens the paired
  standard error by **1.88x**, from 0.0134 to about 0.0071, which takes the smallest
  detectable difference from 0.038 to about 0.020.

`scripts/run_scaffold_cv.py` already implements this, including the paired bootstrap over
all 1197 compounds. It takes `--n_estimators --max_depth --eta --subsample`, so stage 1's
selected configuration is passed straight into it.

The 1.88x is worth being plain about: it is not the 3.16x that independent sampling would
predict, because out-of-fold predictions come from five different models and the folds
differ in difficulty. Even with it, the gaps among the GPT rows, 0.0046 to 0.0104, stay
below what this dataset can resolve. The cross-validation makes the error bars mean
something; it does not make those particular differences significant.

## The budget

Two stages, 9 rows, `exact` trees on CPU throughout, so the numbers are comparable with
the 0.7802 reproduction.

| Stage | What | Fits per row | Fits total |
|---|---|---|---|
| 1. Select | 24 grid configurations on MolE's original split, one deterministic fit each, best mean validation PR-AUC wins | 24 | 216 |
| 2. Error bars | the selected configuration, scaffold-grouped 5-fold CV | 5 | 45 |
| | | **29** | **261** |

**261 fits. Fixed in advance.** Wall-clock on this machine, 8 cores, from a fit-time model
of 0.0298 minutes per feature at 1000 trees and depth 100 (R2 = 0.93):

| Row | Features | Stage 1 | Stage 2 | Row total |
|---|---|---|---|---|
| `rdkit_only` | 138 | 0.5 h | 0.3 h | 0.8 h |
| `mole_only` | 1040 | 3.7 h | 2.1 h | 5.8 h |
| `mole_plus_gpt-4o-mini` | 1078 | 3.8 h | 2.1 h | 6.0 h |
| `mole_plus_rdkit` | 1138 | 4.0 h | 2.3 h | 6.3 h |
| `mole_plus_gpt-4.1-mini` | 1163 | 4.1 h | 2.3 h | 6.4 h |
| `mole_plus_gpt-4.1` | 1236 | 4.4 h | 2.5 h | 6.9 h |
| `mole_plus_gpt-5.2` | 1258 | 4.5 h | 2.5 h | 7.0 h |
| `mole_plus_gpt-4o` | 1306 | 4.6 h | 2.6 h | 7.2 h |
| `mole_plus_gpt-5.1` | 1549 | 5.5 h | 3.1 h | 8.6 h |
| | | **35 h** | **20 h** | **55 h** |

55 hours, about 2.5 days unattended locally. The 41-hour variant is ruled out by the depth
measurement above.

For comparison, the plan this replaces, MolE's own five drawn configurations with five
fits each, was 130 hours across 25 Kaggle sessions and answered a narrower question.

### Where to run it

Locally is simpler than Kaggle here. 55 hours has no 12-hour session cap to work around,
no dataset re-uploads, and it runs on the machine that already produces the reference
0.7802. On Kaggle it is 2 sessions per row, 18 sessions, because 4 cores are about 1.4x
slower and the widest row would otherwise sit right at the 12-hour limit.

### What is still needed in code

Stage 2 is ready. Stage 1 needs a grid mode added to
`scripts/run_mole_protocol_search.py`, which currently samples configurations rather than
enumerating them. That is a flag and a loop, not a new script, and it writes to a new
output directory, leaving every existing result untouched.
