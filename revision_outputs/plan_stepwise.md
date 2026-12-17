# The plan, step by step

Grid as Sebastian proposed, `subsample` fixed at 1.0, `colsample_bytree` left at its
default 1.0. Both at 1.0 means no randomness, so **one fit per configuration**, not five.
Everything runs `tree_method = exact` on CPU, so it is comparable with the 0.7802
reproduction.

The grid, 4 x 3 x 2 = 24 configurations:

| Parameter | Values |
|---|---|
| `max_depth` | 5, 10, 50, 100 |
| `n_estimators` | 100, 300, 1000 |
| `eta` | 0.05, 0.1 |

Nine methods: `mole_only`, `rdkit_only`, `mole_plus_rdkit`, and the six `mole_plus_gpt-*`.

---

## Step 0. Sanity check on MolE alone

Run the 24 configurations on `mole_only` only.

* **24 fits, about 3.7 h.**
* **Pass condition:** the grid selects `1000 / 100 / 0.1` and that cell scores 0.7802.
  It is the one configuration whose answer we already know.
* If it does not, stop and find out why before spending the other 31 hours.

## Step 1. Run the grid on the remaining eight methods

* **192 fits, about 31 h.** Each row is 3.7 to 5.5 h depending on width.
* Output: a complete 24-cell score surface per method, plus the selected configuration
  (best validation PR-AUC) per method.

Running total: 216 fits, about 35 h.

## Step 2. Read off which hyperparameter matters

No new fits. This is pure analysis of Step 1.

The grid is **fully crossed**, so every parameter's effect can be separated cleanly.
That is the key difference from what we have now: today's 596 fits come from random draws,
so the parameters are confounded and the answer is only suggestive.

What to compute:
* Share of score variance explained by each of `max_depth`, `n_estimators`, `eta`.
* The same for `eta x n_estimators` treated as one axis (total shrinkage), since those two
  are not independent.
* Whether the answer is the same for `mole_only` and for the `mole_plus_*` rows.

**Current expectation, to be confirmed or overturned:** `eta` will matter least inside
this grid, `n_estimators` and `eta` will act as one axis, and `max_depth` will be the
separate knob. This is based on `hist` fits, and `exact` may not agree, which is exactly
why Step 2 is worth doing rather than assuming.

## Step 3. Adjust, only if needed

**Decision rule, to keep this from growing without limit:** refine only if a method's
selected configuration sits on an *edge* of the grid, and only along that one axis, and at
most 2 extra values.

* `max_depth = 100` on the edge does **not** need refining. Trees only reach depth 55, so
  100 is already effectively unbounded.
* `n_estimators = 1000` on the edge **does**: try 2000, and 3000 if 2000 still wins.
* `eta = 0.05` on the edge: try 0.03.

**Budget cap: at most 2 extra configurations per method, so at most 18 extra fits,
about 3 h.** If more than half the methods hit an edge, stop and rethink the grid rather
than chasing it.

## Step 4. Error bars, the way Sebastian asked

Take each method's final configuration from Step 2 or 3 and re-evaluate it on 5 different
scaffold splits.

* **5 fits per method, 45 fits, about 20 h.**
* One fit per split is enough, because the fit is deterministic. Repeating it on the same
  split returns the identical number.
* The variance now has exactly one source, which compounds land in the test set, and that
  can be stated in the caption.

Two options, same cost:

| | 5 random scaffold splits | Scaffold-grouped 5-fold CV |
|---|---|---|
| Test compounds per run | 120 | about 240 |
| Coverage | random, some compounds tested twice, some never | every compound exactly once |
| Seeds needed | 5, must be recorded | none, folds are deterministic |
| Measured tightness | baseline | about 1.9x tighter |

The second is what `scripts/run_scaffold_cv.py` already does, and the folds are already
built. The first is closer to his wording. Either is defensible; agree it with him.

---

## Totals

| Step | Fits | Hours |
|---|---|---|
| 0. MolE sanity check | 24 | 3.7 |
| 1. Remaining eight methods | 192 | 31 |
| 2. Importance analysis | 0 | 0 |
| 3. Edge refinement, capped | <= 18 | <= 3 |
| 4. Error bars | 45 | 20 |
| | **<= 279** | **<= 58** |

About two and a half days unattended on 8 CPU cores. Fixed before starting, with Step 3
the only variable part and it is capped.

## What still needs writing

Steps 0 and 1 need a grid mode in `scripts/run_mole_protocol_search.py`, which currently
samples configurations instead of enumerating them. A flag and a loop, writing to a new
output directory. Step 4 is already implemented.
