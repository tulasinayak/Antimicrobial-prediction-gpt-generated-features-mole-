# Table 1 under MolE's published configuration, held fixed

`scripts/run_fixed_config.py --seeds 0 --output_dir results_fixed_config`

Every row uses MolE's selected configuration with **no hyperparameter search at all**:
`n_estimators = 1000, max_depth = 100, eta = 0.1, subsample = 1.0`, raw features (NaN to 0),
no standardisation, no early stopping, no column subsampling, no class weighting, on MolE's
published 957/120/120 scaffold split.

**Tree method.** MolE ran xgboost 1.6.2, whose default for a dataset this size is `exact`.
`exact` is CPU-only — `device=cuda` silently requires `hist` — so everything here is **exact
trees on CPU**, one tree method throughout. This matters: MolE alone reaches **0.7802** pooled
here, against 0.7655 under `hist` on CPU and 0.7146 under `hist` on GPU. The published value is
0.7797, so this run reproduces MolE's own number to within 0.0005.

Two metrics are reported throughout, because Table 1 and MolE use different ones:
**pooled** PR-AUC is `auc(recall, precision)` over all 4,800 compound x strain pairs (MolE's
metric); **per-strain** is the mean `average_precision_score` across the 40 strains (Table 1's
metric).

---

## (a) Fixed configuration vs Table 1, side by side

Per-strain test PR-AUC, ordered by the fixed-configuration result:

| Representation | Fixed config | Table 1 (5 trials) | Diff | Diff / Table 1 SD |
|---|---|---|---|---|
| MolE | **0.7976** | 0.6818 +/- 0.0234 | +0.1158 | 4.9 |
| MolE + GPT-4o-mini | 0.7890 | 0.6825 +/- 0.0251 | +0.1065 | 4.2 |
| MolE + GPT-4.1-mini | 0.7804 | 0.6844 +/- 0.0126 | +0.0960 | 7.6 |
| MolE + GPT-4o | 0.7729 | 0.6898 +/- 0.0075 | +0.0831 | 11.1 |
| MolE + GPT-5.2 | 0.7641 | 0.7102 +/- 0.0164 | +0.0539 | 3.3 |
| MolE + RDKit | 0.7526 | 0.6861 +/- 0.0153 | +0.0665 | 4.3 |
| MolE + GPT-4.1 | 0.7327 | 0.6962 +/- 0.0153 | +0.0365 | 2.4 |
| RDKit descriptors | 0.7109 | 0.6977 +/- 0.0083 | +0.0132 | 1.6 |
| MolE + GPT-5.1 | 0.6520 | 0.6594 +/- 0.0228 | **-0.0074** | -0.3 |

Pooled test PR-AUC, same comparison:

| Representation | Fixed config | Table 1 (5 trials) | Diff |
|---|---|---|---|
| MolE + GPT-4o-mini | 0.7808 | 0.6745 +/- 0.0298 | +0.1063 |
| MolE | 0.7802 | 0.6734 +/- 0.0259 | +0.1068 |
| MolE + GPT-4.1-mini | 0.7684 | 0.6751 +/- 0.0136 | +0.0933 |
| MolE + GPT-4o | 0.7626 | 0.6845 +/- 0.0075 | +0.0781 |
| MolE + GPT-5.2 | 0.7579 | 0.7055 +/- 0.0171 | +0.0524 |
| MolE + RDKit | 0.7393 | 0.6809 +/- 0.0156 | +0.0584 |
| MolE + GPT-4.1 | 0.7219 | 0.6892 +/- 0.0159 | +0.0327 |
| RDKit descriptors | 0.7013 | 0.6905 +/- 0.0069 | +0.0108 |
| MolE + GPT-5.1 | 0.6434 | 0.6439 +/- 0.0209 | **-0.0005** |

Validation figures for every row are in `table_fixed_config.csv` and `per_fit.csv`.

## (b) Are all rows better? No.

**Eight of nine rows improve; one gets worse.** The failing row is the same on both metrics:

| Row that got worse | Fixed config | Table 1 | Diff |
|---|---|---|---|
| MolE + GPT-5.1, per-strain | 0.6520 | 0.6594 | **-0.0074** |
| MolE + GPT-5.1, pooled | 0.6434 | 0.6439 | **-0.0005** |

So the literal answer to *"if all results are better, then yes, we should keep the better
results; otherwise, we can keep the results from the hyperparameter search"* is **no, not all
are better**, and the rule as stated points to keeping the search results.

Two qualifications, because the rule turns on this single row:

1. **The failing margin is inside noise.** -0.0074 is 0.3 standard deviations of Table 1's own
   trial-to-trial spread for that row (SD 0.0228), and -0.0005 pooled is 0.02 SD. This is not a
   row that got meaningfully worse; it is a row that did not move.
2. **At the other end, one row's gain is also inside noise.** RDKit improves by only +0.0132,
   or 1.6 SD. Every other row gains 2.4 to 11.1 SD, which is unambiguous.

A defensible reading is therefore that the rule is satisfied in substance — eight large gains and
one static row — but not literally. The decision is yours; the numbers above are what it rests on.

## (c) MolE + GPT-5.2 against MolE alone: the sign flips

| Protocol | MolE | MolE + GPT-5.2 | Difference |
|---|---|---|---|
| Table 1 (search) | 0.6818 | 0.7102 | **+0.0284 above**, 5/5 trials, p = 0.011 |
| Fixed config, per-strain | 0.7976 | 0.7641 | **-0.0335 below**, 95% CI [-0.0688, -0.0057], p = 0.015 |
| Fixed config, pooled | 0.7802 | 0.7579 | -0.0223 below, 95% CI [-0.0521, +0.0020], p = 0.092 |

**Below, by 0.0335 per-strain.** This corrects an earlier estimate of 0.019 below, which was made
before the run finished.

The direction of the paper's headline result reverses. Under the search protocol GPT-5.2 was the
only row to beat MolE in all five trials; under MolE's own configuration it is 0.0335 behind, and
on per-strain that gap excludes zero in the paired bootstrap. The cause is not that GPT-5.2 got
worse — it gained +0.0539 — but that MolE gained +0.1158, more than twice as much. The reported
benefit came substantially from the depth-10 search space handicapping the MolE baseline.

**No row beats MolE alone under this configuration.** The best any addition manages is
GPT-4o-mini at -0.0086 per-strain (p = 0.315), i.e. indistinguishable from MolE; everything else
is behind it, five of eight significantly so (`bootstrap_paired_vs_mole.csv`).

## (d) Orderings that change between protocols

Rank by per-strain test PR-AUC, 1 = best:

| Representation | Table 1 rank | Fixed-config rank | Shift |
|---|---|---|---|
| MolE | 8 | 1 | +7 |
| MolE + GPT-4o-mini | 7 | 2 | +5 |
| MolE + GPT-4.1-mini | 6 | 3 | +3 |
| MolE + GPT-4o | 4 | 4 | 0 |
| MolE + GPT-5.2 | 1 | 5 | -4 |
| MolE + RDKit | 5 | 6 | -1 |
| MolE + GPT-4.1 | 3 | 7 | -4 |
| RDKit descriptors | 2 | 8 | -6 |
| MolE + GPT-5.1 | 9 | 9 | 0 |

**Spearman correlation between the two orderings is -0.27.** The protocols do not merely rescale
the table; they produce a nearly unrelated, slightly inverted ranking. Only GPT-4o, GPT-5.1 and
approximately MolE + RDKit hold their position.

The two pairs that matter for the paper's claims both flip:

- **MolE vs RDKit descriptors.** Table 1: RDKit ahead by 0.0159. Fixed config: MolE ahead by
  0.0867, 95% CI [0.0271, 0.1627], p = 0.001. This is the collaborator's objection, and it
  resolves cleanly in his favour — MolE sitting below RDKit was an artefact of a search space
  that cannot reach depth 100. Under his configuration MolE leads by a margin excluding zero.
- **MolE vs MolE + GPT-5.2.** Flips as set out in (c).

**One thing that does *not* change: the validation/test inversion.** MolE + GPT-5.1 has the
*highest* validation PR-AUC of all nine rows (0.7137 pooled, 0.7243 per-strain) and the *lowest*
test PR-AUC (0.6434, 0.6520). That happens here with no search and no model selection whatsoever,
so the inversion the reviewers criticised cannot be attributed to our hyperparameter search. It
is a property of a 120-compound scaffold-held-out test set.

## (e) Runtime and compute

| | |
|---|---|
| Fits | 10 (9 rows, plus a second seed on RDKit to verify determinism) |
| Fitting time | 418 minutes = **7.0 CPU-hours** |
| Wall clock | 17:49 to 00:34, 6 h 45 min, single process |
| Per fit | 6.7 min (138 features) to 61.4 min (1,306 features) |
| Hardware | CPU, exact trees, no GPU |
| Bootstrap | 2,000 draws x 9 rows, about 2 minutes, no refitting |
| Library | xgboost 3.2.0 |

Cost scales with feature count at roughly 0.038 minutes per feature per fit.

---

## Determinism: one fit per row, and no standard deviation

The configuration sets `subsample = 1.0` and leaves `colsample_bytree = 1.0`, so nothing in the
fit is stochastic and the random seed has no effect. This was verified rather than assumed: the
RDKit row was fitted twice, with seeds 0 and 1, and the two fits agree to 12 decimal places on
all four metrics.

A standard deviation over seeds would therefore be **exactly 0.0000** by construction, not a
small number, and reporting one would be meaningless. Table 1's `+/-` is not comparable to this
column: it comes from re-running the *hyperparameter search* five times, and with the
configuration fixed the thing that varied has been removed.

| Representation | Fits | Distinct test values |
|---|---|---|
| MolE | 1 | 1 |
| RDKit descriptors | 2 | 1 |
| all others | 1 | 1 |

## Uncertainty from the test set instead: compound-level bootstrap

Since there is no seed variance, uncertainty is estimated by resampling the 120 test compounds
with replacement, 2,000 draws, recomputing both metrics on each draw. The same draws are used for
every row, so paired differences between rows are paired on the draw. No refitting is involved —
this runs off the saved per-pair predictions.

| Representation | Per-strain | 95% CI | Pooled | 95% CI |
|---|---|---|---|---|
| MolE | 0.7976 | [0.6858, 0.8846] | 0.7802 | [0.6352, 0.8687] |
| MolE + GPT-4o-mini | 0.7890 | [0.6782, 0.8778] | 0.7808 | [0.6394, 0.8692] |
| MolE + GPT-4.1-mini | 0.7804 | [0.6615, 0.8724] | 0.7684 | [0.6196, 0.8624] |
| MolE + GPT-4o | 0.7729 | [0.6465, 0.8707] | 0.7626 | [0.6133, 0.8596] |
| MolE + GPT-5.2 | 0.7641 | [0.6373, 0.8666] | 0.7579 | [0.6081, 0.8555] |
| MolE + RDKit | 0.7526 | [0.6217, 0.8563] | 0.7393 | [0.5810, 0.8455] |
| MolE + GPT-4.1 | 0.7327 | [0.5890, 0.8456] | 0.7219 | [0.5561, 0.8350] |
| RDKit descriptors | 0.7109 | [0.5596, 0.8358] | 0.7013 | [0.5268, 0.8226] |
| MolE + GPT-5.1 | 0.6520 | [0.4973, 0.7837] | 0.6434 | [0.4579, 0.7720] |

**The absolute CIs are very wide — roughly 0.23 across, overlapping almost completely.** On 120
test compounds, no single row's absolute PR-AUC is pinned down better than about +/- 0.06. That
is the deeper point behind the reviewers' complaint, and it applies to the published 0.7797 as
much as to anything here.

Paired differences against MolE are far tighter, which is why they are the right thing to report:

| Representation | Per-strain diff | 95% CI | p |
|---|---|---|---|
| MolE + GPT-4o-mini | -0.0086 | [-0.0268, +0.0082] | 0.315 |
| MolE + GPT-4.1-mini | -0.0172 | [-0.0364, -0.0026] | 0.013 |
| MolE + GPT-4o | -0.0247 | [-0.0483, -0.0058] | 0.006 |
| MolE + GPT-5.2 | -0.0335 | [-0.0688, -0.0057] | 0.015 |
| MolE + RDKit | -0.0450 | [-0.0956, -0.0083] | 0.007 |
| MolE + GPT-4.1 | -0.0649 | [-0.1351, -0.0072] | 0.024 |
| RDKit descriptors | -0.0867 | [-0.1627, -0.0271] | 0.001 |
| MolE + GPT-5.1 | -0.1456 | [-0.2275, -0.0688] | 0.000 |

## Caveats to carry into the paper

1. **One deterministic fit per row, no seed spread.** As above; uncertainty comes from the
   test-set bootstrap rather than from seeds.
2. **The side-by-side in (a) compares a single deterministic point against a five-trial mean.**
   The two columns are not the same kind of quantity.
3. **Part of every (a) difference is the tree method, not the hyperparameters.** Table 1 used
   `hist`; this run uses `exact`. For MolE alone the tree method is worth +0.0147 pooled on CPU
   (0.7655 to 0.7802), so it is a minority of the +0.1068 total but not nothing. Separating the
   two cleanly would need Table 1's search re-run under `exact`, which was not done here.
4. **No feature-importance attribution yet.** This run saves per-pair predictions but not the
   fitted models, so which features drive the result cannot be answered from these outputs; it
   needs a repeat pass that dumps importances.

## Files

| File | Contents |
|---|---|
| `answers_a_to_e.md` | This document — the written answers. Kept under its own name because `results.md` is regenerated by the runner and would overwrite it |
| `per_fit.csv` | Every fit: row, seed, config, tree method, feature count, minutes, validation and test on both metrics |
| `table_fixed_config.csv` | The aggregated main table, regenerated on every run |
| `results.md` | Auto-generated summary from the runner; superseded by this document |
| `bootstrap_ci.csv` | Point estimate, 95% CI and bootstrap SD per row |
| `bootstrap_paired_vs_mole.csv` | Paired differences against MolE, both metrics |
| `test_predictions_<row>_seed0.csv` | Per-pair test predictions, 4,800 rows each |
