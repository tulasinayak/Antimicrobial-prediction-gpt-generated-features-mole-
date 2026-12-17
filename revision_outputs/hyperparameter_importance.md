# Which hyperparameter matters, and why adding features hurts

Both questions answered from the 596 fits already on disk
(`results/*/fits.csv`, 39 distinct configurations, 4 representations).

**Caveat that applies to everything below.** Every one of those fits used `hist`, not
`exact`. Under `exact`, MolE's 1000-tree depth-100 configuration gives 0.7802, the best
number we have, while in the `hist` fits that same corner of the space is the worst. So the
direction of the `n_estimators` effect may not survive the switch to `exact`. Treat this as
"where to look first", not as a result.

## 1. Inside the proposed grid, eta is the least important of the three

Over the whole of MolE's original space, `eta` looks dominant, 53% of the variance in test
PR-AUC. That is an artifact of `eta = 1` being catastrophic (mean test 0.4360 against 0.7301
at `eta = 0.05`), and the proposed grid already excludes it.

Restricting to `eta` in {0.05, 0.1}, the two values actually proposed, the order reverses:

| Representation | n_estimators | max_depth | subsample | eta |
|---|---|---|---|---|
| `mole_only` | **49.5%** | 21.7% | 29.9% | 2.4% |
| `mole_plus_gpt-5.2` | **61.4%** | 23.8% | 8.1% | 7.5% |
| `rdkit_only` | 22.2% | **44.4%** | 39.1% | 0.0% |

Share of test-PR-AUC variance explained by each parameter's levels. The gap between
`eta = 0.05` and `eta = 0.1` is 0.0116, 0.0145 and 0.0005 on the three rows. The two values
are close to interchangeable.

## 2. eta and n_estimators are not independent

What controls capacity is roughly their product, the total shrinkage applied. On
`mole_only`, grouping by `eta * n_estimators`:

| eta x n_estimators | Mean test PR-AUC | Fits |
|---|---|---|
| 1.5 | 0.7328 | 15 |
| 3.0 | 0.7354 | 10 |
| 5.0 | 0.7517 | 25 |
| 30.0 | 0.7073 | 5 |
| 50.0 | 0.6958 | 20 |
| 100.0 | 0.6948 | 5 |

Spearman = -0.519, p < 0.0001. Less total fitting is better, at least under `hist`.

This is the useful way to read the proposed grid. Its six `eta` x `n_estimators` cells give
shrinkage values 5, 10, 15, 30, 50 and 100, a clean spread over the range that matters, with
MolE's own configuration at the top end. So the grid is well designed on this axis, and the
honest answer to "which of the three should we adjust" is that **two of them act as one
axis, and `max_depth` is the separate one.**

## 3. Why "MolE + X" is not automatically at least as good as MolE

The intuition is that the model can ignore the extra columns. It cannot, for a mechanical
reason: XGBoost picks each split greedily by training gain, and with `colsample_bytree = 1.0`
every tree sees every feature at every split. An irrelevant feature only has to look best
once, on the rows reaching that node, to take a split. At a median depth of 41 the nodes are
tiny and spurious splits are easy to find.

The effect is measurable and monotone:

| | Spearman vs test PR-AUC | p |
|---|---|---|
| Number of GPT features added | -0.771 | 0.072 |
| Share of total gain the model spends on GPT features | **-0.943** | **0.005** |

GPT-5.1 adds 509 columns, the model spends 21.0% of its gain on them, and test drops 0.137
below MolE. GPT-4o-mini adds 38, the model spends 1.4%, and test is unchanged. Nothing in
between breaks the pattern.

So "the model can just pick the MolE features and ignore the rest" is the right intuition
for an idealised learner and the wrong one for greedy boosting on 120 test compounds. Worth
saying to reviewers before they raise it.

One concrete lever exists if we wanted to protect against this: `colsample_bytree < 1`
limits how many features compete for each split. We are deliberately not adding it, since it
would reintroduce a randomness source and a fourth grid dimension. It is better reported as
a finding than engineered away.
