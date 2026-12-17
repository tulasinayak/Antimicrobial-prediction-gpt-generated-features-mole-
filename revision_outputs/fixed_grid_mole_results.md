# Step 0 result: the 24-configuration grid on MolE

`scripts/run_fixed_grid.py --rows mole_only --tree_method exact --device cpu`, 24
configurations, one deterministic fit each, 4.0 h on 8 CPU cores.
Raw fits in `results/fixed_grid_mole/fits.csv`.

## The pass condition is met

| | Validation | Test |
|---|---|---|
| MolE published | 0.7010 | 0.7798 |
| Grid cell `1000 / 100 / 0.1` | 0.7021 | 0.7802 |

The grid contains their configuration, reproduces it to +0.0005, **and selects it**: its
validation PR-AUC of 0.7021 is the highest of all 24. Their protocol was not unlucky in its
selection rule. The machinery is sound and the other eight methods can be run on it.

## The two surfaces, and why selection fails

Test PR-AUC:

| depth \ trees x eta | 100 / 0.05 | 100 / 0.1 | 300 / 0.05 | 300 / 0.1 | 1000 / 0.05 | 1000 / 0.1 |
|---|---|---|---|---|---|---|
| 5 | 0.6982 | 0.7059 | 0.6954 | 0.6923 | 0.6752 | 0.6856 |
| 10 | 0.7773 | 0.7518 | 0.7491 | 0.7292 | 0.7353 | 0.7250 |
| 50 | **0.8030** | 0.7884 | 0.7931 | 0.7803 | 0.7883 | 0.7795 |
| 100 | 0.8020 | 0.7875 | 0.7905 | 0.7817 | 0.7834 | *0.7802* |

Validation PR-AUC:

| depth \ trees x eta | 100 / 0.05 | 100 / 0.1 | 300 / 0.05 | 300 / 0.1 | 1000 / 0.05 | 1000 / 0.1 |
|---|---|---|---|---|---|---|
| 5 | 0.6305 | 0.6673 | 0.6819 | 0.6827 | 0.6982 | 0.6847 |
| 10 | 0.6211 | 0.6537 | 0.6700 | 0.6809 | 0.6974 | 0.6932 |
| 50 | 0.6222 | 0.6688 | 0.6837 | 0.6840 | 0.6925 | 0.6921 |
| 100 | 0.6163 | 0.6724 | 0.6819 | 0.6943 | 0.6948 | ***0.7021*** |

Italic is MolE's configuration, bold is the best cell in that table.

**The two surfaces depend on different parameters.** Share of variance explained, on a
fully crossed grid so the effects do not confound:

| | `max_depth` | `n_estimators` | `eta` | `eta x n_estimators` |
|---|---|---|---|---|
| Test PR-AUC | **92.3%** | 4.1% | 1.1% | 5.4% |
| Validation PR-AUC | 1.1% | 71.1% | 9.2% | **95.5%** |

Marginal means make the same point:

| Parameter | Span in test | Span in validation |
|---|---|---|
| `max_depth` | **0.0967** | 0.0076 |
| `n_estimators` | 0.0202 | 0.0503 |
| `eta` | 0.0086 | 0.0155 |
| `eta x n_estimators` | 0.0275 | **0.0732** |

So: **test performance is almost entirely a function of tree depth, and the validation set
is almost blind to tree depth.** Validation instead tracks total shrinkage,
`eta x n_estimators`, which barely moves test at all.

That is the mechanism behind every selection problem we have documented. It is not that
validation is noisy around the right answer. It is that validation varies along one axis
and test along a different one. Selecting on validation optimises the parameter that does
not matter and chooses effectively at random along the one that does.

Consequences, in order of importance:

1. **Answer to "which hyperparameter should we adjust": `max_depth`, decisively.** It
   accounts for 92.3% of the variance in test PR-AUC. `eta` accounts for 1.1% and the two
   proposed values differ by 0.0086, so it hardly matters which is used.
2. **But no validation-based search can find it**, because validation moves only 0.0076
   across the whole depth range. This is a property of the 120-compound split, not of the
   grid.
3. **Selection leaves 0.0227 on the table**: the best cell is 0.8030, the selected cell is
   0.7802.
4. **Two configurations beat MolE's published number**, `50 / 100 / 0.05` at 0.8030 and
   `100 / 100 / 0.05` at 0.8020. Both lie inside MolE's own original grid. Both have
   near-bottom validation scores, 0.6222 and 0.6163, so no protocol selecting on this
   validation set would ever pick them.

## Depth is the axis, and it saturates by 50

Mean test PR-AUC by depth: 5 -> 0.6921, 10 -> 0.7446, 50 -> **0.7888**, 100 -> 0.7875.

The big move is between 10 and 50, and 50 and 100 are the same within noise, consistent
with the measurement that trees only ever reach depth 55.

## On refining the grid

The aggregate flags `n_estimators` and `eta` as "on an edge", since the selected cell uses
the largest value of each. **Refining along either would be a mistake.** Validation rises
with more trees (0.6440 -> 0.6824 -> 0.6944) while test falls (0.7643 -> 0.7514 -> 0.7441).
Extending to 2000 trees would very likely raise the validation score, move the selection,
and lower the test score. The edge rule was written for a grid whose selector tracks the
objective, and this one does not.

The informative refinement is the opposite one: fill in the gap between depth 10 and 50,
where the entire effect lives. Depths 20 and 30, crossed with the existing trees and eta,
is 12 fits and about 2 h.

Worth being clear about what that buys: it would sharpen the description of the surface,
but it would **not** change which configuration gets selected, because validation is flat
in depth. If the aim is a better-performing model rather than a better-described one, the
fix is not a finer grid but a better selection signal.
