# Ranking the GPT feature sets by how much the model actually uses them

## Why this exists

Table 1 ranks the representations by test pooled PR-AUC. Under MolE's published
configuration that ranking puts `MolE + GPT-4o-mini` first at 0.7808, just above MolE alone
at 0.7802.

That reading does not survive contact with the feature importances. GPT-4o-mini contributes
38 columns, and the fitted model gives those 38 columns **1.35% of its total gain**. The
paired compound-level bootstrap puts the 0.0005 difference against MolE at **p = 0.92**
(`results_fixed_config/bootstrap_paired_vs_mole.csv`). That row is MolE with a rounding
error attached, and it ranks first because it changed the model least.

So ranking by test score ranks the GPT feature sets by how little they did. This report
ranks them instead by how much the fitted model leaned on the GPT block, and reports the
test score alongside rather than as the criterion.

MolE alone and RDKit alone are held out as baselines and are not ranked. They have no GPT
block, so the criterion is undefined for them.

## Where the numbers come from

| Quantity | File | Column | Produced by |
|---|---|---|---|
| Per-feature importance | `results_fixed_config/importance/mole_plus_<model>_importance.csv` | `total_gain` | `scripts/importance_fixed_config.py` |
| Block membership | same file | `block` | prefix `mole_` / `strain_` / `gpt_` |
| Test and validation scores | `results_fixed_config/table_fixed_config.csv` | `test_pooled`, `val_pooled` | `scripts/run_fixed_config.py` |
| Paired p-values | `results_fixed_config/bootstrap_paired_vs_mole.csv` | `pooled_p` | `scripts/bootstrap_ci.py` |
| The ranking itself | `figures/attribution/attribution_ranking.csv` | all | `scripts/plot_feature_attribution.py` |

Every row was fitted with MolE's published configuration, `n_estimators=1000`,
`max_depth=100`, `eta=0.1`, `subsample=1.0`, `objective=binary:logistic`, on MolE's
committed 957 / 120 / 120 scaffold split, raw features with `fillna(0)`, no scaling, no
early stopping, no class weighting. Because `subsample=1.0` and `colsample_bytree=1.0`, the
fit consults no random number generator and is bit-identical on every repeat, so the
importances are a property of the configuration and the data, not of a seed.
`importance_fixed_config.py` verifies this rather than assuming it: each refit's test
pooled PR-AUC is compared against the value `run_fixed_config.py` recorded, and the run
aborts on any mismatch above 1e-9.

## How the rank was computed

Four steps.

**1. Importance per feature.** `booster.get_score(importance_type="total_gain")`, which is
the summed loss reduction over every split that used that feature across all 1000 trees.
Features the model never split on are present in the file with `total_gain = 0`.

**2. Share of the model.** Each feature's `total_gain` divided by the sum over all
features, so the shares add to 100% within a row. Blocks are then summed:

```python
d["share"] = d.total_gain / d.total_gain.sum()
gpt_gain_share_pct = d[d.block == "gpt"].share.sum() * 100
```

Rows are sorted by `total_gain` descending and assigned ranks 1 upward, which gives
`gpt_in_top10`, the count of GPT features among the model's ten most important features
overall, and `best_gpt_rank`, the position of the highest-placed GPT feature.

**3. The sort.** From `ranked()` in `scripts/plot_feature_attribution.py`:

```python
r = s[~s.row.isin(("MolE", "RDKit descriptors"))].copy()
r = r.sort_values(["gpt_in_top10", "gpt_gain_share_pct", "test_pooled"],
                  ascending=[False, False, False])
```

The primary key is the count in the top 10, the tie-break is the total GPT gain share, and
the test score is only the third tie-break. This is the ordering you asked for, how many
GPT features reach the top 10, with the test score demoted.

**4. Why a share and not a count.** The blocks are very different widths, 1000 MolE
dimensions against 38 to 509 GPT columns and 40 strain indicators. Counting important
features would simply reward whichever block has more columns, so the criterion is the
fraction of the model's gain the block takes. `block_summary.csv` also reports mean gain per
feature, which normalises the other way.

## The ranking

| Rank by GPT use | Representation | GPT in top 10 | GPT in top 20 | GPT gain % | Best GPT feature | Its rank | Its share | Test | Rank by test |
|---|---|---|---|---|---|---|---|---|---|
| 1 | MolE + GPT-5.1 | 2 | 3 | 20.96 | `gpt_chelation_potential_index` | 1 | 8.92% | 0.6434 | 6 |
| 2 | MolE + GPT-4.1 | 1 | 1 | 14.07 | `gpt_num_brenk_alerts` | 1 | 10.40% | 0.7219 | 5 |
| 3 | MolE + GPT-5.2 | 1 | 2 | 10.42 | `gpt_enzyme_active_site_mimicry_score_est` | 3 | 3.36% | 0.7579 | 4 |
| 4 | MolE + GPT-4.1-mini | 1 | 1 | 3.17 | `gpt_molecular_weight` | 7 | 1.50% | 0.7684 | 2 |
| 5 | MolE + GPT-4o | 1 | 1 | 2.13 | `gpt_molecular_weight` | 9 | 1.30% | 0.7626 | 3 |
| 6 | MolE + GPT-4o-mini | 0 | 0 | 1.35 | `gpt_num_bonds` | 29 | 0.56% | 0.7808 | 1 |

Baselines, not ranked: MolE alone 0.7802, RDKit alone 0.7013, MolE + RDKit 0.7393.

### The result

**Spearman between GPT gain share and test pooled PR-AUC is −0.943, p = 0.0048.**
Pearson is −0.926, p = 0.0079. Using the primary sort key instead of the tie-break,
Spearman between `gpt_in_top10` and test is −0.845, p = 0.034.

The ranking by GPT use is almost the exact inverse of the ranking by test score. The only
inversion is GPT-4o-mini and GPT-4.1-mini swapping places, and those two differ by 0.006
pooled PR-AUC, well inside the 0.038 the paired bootstrap says is distinguishable.

The honest reading: **there is no representation that both leans on the GPT features and
performs well.** The more weight a model puts on the GPT block, the worse it scores, and
the relationship is monotone over all six.

## The full block decomposition

From `results_fixed_config/importance/block_summary.csv`.

| Representation | MolE gain % | Strain gain % | GPT gain % | GPT columns | Used at least once | Used % |
|---|---|---|---|---|---|---|
| MolE + GPT-5.1 | 61.94 | 17.10 | 20.96 | 509 | 467 | 91.7 |
| MolE + GPT-4.1 | 68.40 | 17.53 | 14.07 | 196 | 158 | 80.6 |
| MolE + GPT-5.2 | 72.28 | 17.30 | 10.42 | 218 | 199 | 91.3 |
| MolE + GPT-4.1-mini | 79.73 | 17.09 | 3.17 | 123 | 99 | 80.5 |
| MolE + GPT-4o | 80.62 | 17.24 | 2.13 | 266 | 61 | 22.9 |
| MolE + GPT-4o-mini | 81.51 | 17.14 | 1.35 | 38 | 35 | 92.1 |

Two things worth noticing.

**The strain indicators are a constant.** All six rows give the 40 strain one-hots between
17.09% and 17.53% of the gain. Nothing the GPT block does disturbs that, so the GPT block
takes its share out of the MolE embedding, not out of the strain information. MolE's share
falls from 81.51% to 61.94% as the GPT share rises from 1.35% to 20.96%. The two move
together almost exactly, Pearson -0.9998 over the six rows.

**GPT-4o is the one structural outlier.** It offers 266 columns and the model splits on only
61 of them, 22.9%, where every other row uses 80% or more. So GPT-4o's low gain share is not
the model declining a small block, it is the model discarding three quarters of a large one.

## Top 10 features of every row

The GPT entries are marked. Everything unmarked is a MolE embedding dimension.

**MolE + GPT-5.1** (test 0.6434)

| Rank | Feature | Share |
|---|---|---|
| 1 | **`gpt_chelation_potential_index`** | 8.92% |
| 2 | `mole_153` | 4.72% |
| 3 | `mole_930` | 4.01% |
| 4 | `mole_409` | 2.78% |
| 5 | **`gpt_metal_binding_site_count_soft`** | 2.14% |
| 6 | `mole_0` | 2.11% |
| 7 | `mole_297` | 1.34% |
| 8 | `mole_680` | 1.32% |
| 9 | `mole_474` | 1.23% |
| 10 | `mole_105` | 1.21% |

**MolE + GPT-4.1** (test 0.7219)

| Rank | Feature | Share |
|---|---|---|
| 1 | **`gpt_num_brenk_alerts`** | 10.40% |
| 2 | `mole_228` | 4.93% |
| 3 | `mole_531` | 2.96% |
| 4 | `mole_759` | 2.65% |
| 5 | `mole_818` | 2.50% |
| 6 | `mole_293` | 2.30% |
| 7 | `mole_68` | 1.76% |
| 8 | `mole_467` | 1.61% |
| 9 | `mole_466` | 1.56% |
| 10 | `mole_905` | 1.31% |

**MolE + GPT-5.2** (test 0.7579)

| Rank | Feature | Share |
|---|---|---|
| 1 | `mole_228` | 6.45% |
| 2 | `mole_260` | 4.43% |
| 3 | **`gpt_enzyme_active_site_mimicry_score_est`** | 3.36% |
| 4 | `mole_68` | 1.83% |
| 5 | `mole_564` | 1.79% |
| 6 | `mole_930` | 1.77% |
| 7 | `mole_207` | 1.40% |
| 8 | `mole_211` | 1.28% |
| 9 | `mole_758` | 1.28% |
| 10 | `mole_0` | 1.13% |

**MolE + GPT-4.1-mini** (test 0.7684)

| Rank | Feature | Share |
|---|---|---|
| 1 | `mole_260` | 7.82% |
| 2 | `mole_228` | 5.86% |
| 3 | `mole_726` | 2.90% |
| 4 | `mole_930` | 2.44% |
| 5 | `mole_778` | 1.56% |
| 6 | `mole_0` | 1.53% |
| 7 | **`gpt_molecular_weight`** | 1.50% |
| 8 | `mole_172` | 1.45% |
| 9 | `mole_68` | 1.27% |
| 10 | `mole_758` | 1.26% |

**MolE + GPT-4o** (test 0.7626)

| Rank | Feature | Share |
|---|---|---|
| 1 | `mole_260` | 7.46% |
| 2 | `mole_228` | 6.55% |
| 3 | `mole_726` | 3.16% |
| 4 | `mole_930` | 1.90% |
| 5 | `mole_68` | 1.74% |
| 6 | `mole_207` | 1.44% |
| 7 | `mole_0` | 1.40% |
| 8 | `mole_758` | 1.33% |
| 9 | **`gpt_molecular_weight`** | 1.30% |
| 10 | `mole_211` | 1.26% |

**MolE + GPT-4o-mini** (test 0.7808)

| Rank | Feature | Share |
|---|---|---|
| 1 | `mole_260` | 8.23% |
| 2 | `mole_228` | 6.11% |
| 3 | `mole_726` | 3.11% |
| 4 | `mole_930` | 2.50% |
| 5 | `mole_0` | 1.55% |
| 6 | `mole_68` | 1.49% |
| 7 | `mole_778` | 1.38% |
| 8 | `mole_758` | 1.35% |
| 9 | `mole_207` | 1.23% |
| 10 | `mole_172` | 1.22% |

Its best GPT feature, `gpt_num_bonds`, is rank 29 at 0.56%.

### What the top features say

The three best-scoring rows all have the same top 10 up to small permutations:
`mole_260`, `mole_228`, `mole_726`, `mole_930`, `mole_0`, `mole_68`, `mole_758`. That is
MolE's own signal, and it is stable. The single GPT feature that breaks into those lists is
`gpt_molecular_weight`, at rank 7 and rank 9, which is a quantity RDKit computes exactly.

The two worst-scoring rows have a GPT feature at **rank 1 of the whole model**, and their
MolE top 10 is a different and unfamiliar set, `mole_153`, `mole_409`, `mole_531`,
`mole_759`, `mole_818`. So the heavy GPT feature does not sit on top of MolE's usual signal,
it displaces it. The model reorganises around the GPT feature and lands lower.

## One explanation that was tested and does not hold

The obvious hypothesis is that the heavy GPT rows are leaning on invented, non-computable
quantities, the `_est` and `_score` and `_index` names, while the light rows lean on
tool-computable descriptors. Recorded in `figures/attribution/speculative_vs_concrete.csv`.

| Representation | GPT gain % | Speculative share of that | Top GPT feature | Speculative? |
|---|---|---|---|---|
| GPT-5.1 | 20.96 | 48.2% | `gpt_chelation_potential_index` | yes |
| GPT-4.1 | 14.07 | 0.02% | `gpt_num_brenk_alerts` | no |
| GPT-5.2 | 10.42 | 80.6% | `gpt_enzyme_active_site_mimicry_score_est` | yes |
| GPT-4.1-mini | 3.17 | 0.0% | `gpt_molecular_weight` | no |
| GPT-4o | 2.13 | 0.0% | `gpt_molecular_weight` | no |
| GPT-4o-mini | 1.35 | 10.4% | `gpt_num_bonds` | no |

**Spearman between the speculative share and test score is −0.41, p = 0.42.** Not
significant, and GPT-4.1 breaks it outright: it carries 14.07% GPT gain with 0.02% of that
speculative, its top feature being a Brenk alert count, which RDKit computes exactly, and it
still scores second worst at 0.7219.

So the damage is not caused by GPT inventing unmeasurable quantities. A concrete,
tool-computable GPT feature taken as rank 1 hurts the model just as much. The problem is the
weight, not the kind of feature.

## How to state this in the paper

Ranking by test score ranks the GPT feature sets by how little they changed the model.
GPT-4o-mini is first because its 38 columns take 1.35% of the gain, leaving essentially MolE
alone, and the paired bootstrap cannot separate it from MolE at p = 0.92. Ranking by how
much the model actually uses the GPT block gives nearly the exact opposite ordering,
Spearman −0.943, p = 0.0048.

That is a more defensible claim than "GPT-4o-mini helps", and it answers the reviewer
question of whether the GPT features are doing anything. They are, in some rows, and where
they do the model gets worse.

The closest thing to a positive result is **MolE + GPT-4.1-mini**: 3.17% of the gain,
`gpt_molecular_weight` at rank 7, test 0.7684. It is 0.0119 below MolE, inside the 0.038
noise threshold, so it ties the baseline while genuinely using a GPT feature. The accurate
framing is "ties the baseline while using GPT features", not "performs well because of
them".

## Caveats

1. **Six points.** The correlation is computed over six representations. It is strong and
   significant, but it is six points, and the ordering of the three best is inside the noise
   of the test split.

2. **One configuration.** All of this is under MolE's published hyperparameters. A different
   configuration would redistribute the gain. The configuration is fixed deliberately so the
   six rows are comparable, but the attribution is conditional on it.

3. **`total_gain` is not causal.** It records where the fitted trees found loss reduction,
   not what would happen if the block were removed. The direct test is the ablation, which
   is what `kaggle/05_gpt_only_tuning_protocol` runs, the GPT features on their own with no
   MolE embedding underneath. The one such row already measured, `gpt_only_gpt-5.2`, scored
   test 0.6362 ± 0.0145 against MolE's 0.7146, 0 wins in 5 trials, paired t p = 0.005.

4. **Correlated features split the credit.** Where a GPT column duplicates a MolE dimension,
   the trees split the gain between them arbitrarily. This mainly affects the concrete
   descriptors, `gpt_molecular_weight` and similar, and it means the GPT share is a lower
   bound on redundancy, not a measure of unique contribution.

5. **The GPT vocabularies barely overlap.** Comparing "which GPT features matter" across
   models is not meaningful, because the models propose different features. Only the share
   the block takes is comparable, which is why the ranking uses shares and counts rather
   than named features.

## Reproducing it

```
python -I scripts/importance_fixed_config.py          # refits and dumps importances
python -I scripts/plot_feature_attribution.py         # ranking, stats and the three figures
```

Outputs under `figures/attribution/`: `attribution_ranking.csv`, `attribution_stats.csv`,
`speculative_vs_concrete.csv`, and `fig1_gain_share`, `fig2_gain_vs_score`,
`fig3_top_features`, each as `.png` and `.pdf`.
