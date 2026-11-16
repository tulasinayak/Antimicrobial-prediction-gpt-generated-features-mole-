# Verification against MolE's own repository

Checked every claim we make about MolE's protocol against their published code and data,
cloned from `https://github.com/rolayoalarcon/mole_antimicrobial_potential` (the repository
named in the paper's Code availability statement).

Files read:

* `workflow/02.model_training.ipynb` — the search
* `workflow/03.model_evaluation.ipynb` — the selection
* `data/02.model_training/strain_performance.tsv.gz` — their committed search results

Everything we claim is confirmed. Their data file also settles two points we had only
inferred, and one of our descriptions needs a small correction.

## 1. Search space: confirmed, including the key order

Their `02.model_training.ipynb`:

```python
XGB_PARAMS = {"nthread": 20,
              "n_estimators":[30, 100, 300, 500, 1000],
              "max_depth": [5, 10, 50, 100],
              "eta":[0.3, 0.1, 0.05, 1],
              "subsample": [0.3, 0.5, 0.8, 1.0],
              "objective": "binary:logistic"}
```

Identical to our `SPACE`, values and order. `select_params` walks the dictionary and calls
`random.choice` only on the entries that are lists, so `nthread` and `objective` are
skipped and the draw order is n_estimators, max_depth, eta, subsample — which is the order
our implementation uses, and it is load-bearing because it fixes the RNG sequence.

```python
def select_params(original_config):
    model_config = original_config.copy()
    for key, value in model_config.items():
        if type(value) == list:
            model_config[key] = random.choice(value)
        ...
```

Independent choice per key, drawn with replacement. Confirmed.

## 2. Five configurations x five fits: confirmed by the data, not by the notebook

`strain_performance.tsv.gz` holds 25 rows per representation, 5 distinct `model` values x
5 `train` values, for MolE, ecfp4 and chemDesc. That is the 5 x 5 we implement.

**A discrepancy worth knowing about.** The committed notebook cannot produce that file.
`eval_models` is defined with `n_train = 1, n_models = 1` and cell 13 calls it as
`eval_models(dataset_representation=representation)` with no arguments, so running the
notebook as committed would do one configuration and one fit. They evidently ran it with
other arguments and committed the defaults. This does not affect us — we matched their
data, which is the thing that produced the published numbers — but it means their repo as
checked out does not reproduce their own results file.

## 3. Sampling with replacement: confirmed directly

`model_0` and `model_1` drew the **same** configuration, `1000 / 100 / 0.1 / 0.5`. So their
five draws were only four distinct configurations. This is what sampling with replacement
looks like, and it is what our `random.choice` per key reproduces.

## 4. The winning configuration: confirmed

| | |
|---|---|
| `n_estimators` | 1000 |
| `max_depth` | 100 |
| `eta` | 0.1 |
| `subsample` | 1.0 |
| `objective` | `binary:logistic` |
| `nthread` | 20 |

`model_3`, validation 0.700966, test **0.779761**. That is the published 0.7798, and it is
the configuration we hold fixed in `results_fixed_config`.

## 5. Determinism: proved by their own file

Their five fits of `model_3`:

```
model_3 train_0   validation 0.700966   test 0.779761
model_3 train_1   validation 0.700966   test 0.779761
model_3 train_2   validation 0.700966   test 0.779761
model_3 train_3   validation 0.700966   test 0.779761
model_3 train_4   validation 0.700966   test 0.779761
```

Standard deviation exactly 0.00e+00 on both, while every other configuration has non-zero
spread (0.013 to 0.036). `model_3` is the only one with `subsample = 1.0`.

This is the strongest possible confirmation that their published result has no standard
deviation by construction rather than by omission, and it is visible in their own released
data. Our own seed test reproduced the same behaviour independently.

## 6. Selection rule: confirmed

`03.model_evaluation.ipynb`:

```python
performance_avgs = performance_df.groupby("experiment_id")["validation_prauc"].mean()
...
mole_performance[mole_performance["validation_prauc"] == mole_performance["validation_prauc"].max()]
```

Group by configuration, mean validation PR-AUC, take the maximum. Exactly our
`val=("valid_prauc","mean")` followed by the per-trial argmax.

## 7. Metric: confirmed as trapezoidal, pooled

```python
pr, rec, _ = precision_recall_curve(y_true, y_score[:, 1])
out_dict = {..., f"{split_name}_prauc": auc(rec, pr), ...}
```

`auc(rec, pr)` over the whole stacked label vector, no per-strain grouping. This is what we
report, and it confirms that Table 5's "pooled test PR-AUC" label is correct and needs no
change to "AP".

## 8. Preprocessing: confirmed

```python
data_df.columns = [str(c) for c in data_df.columns]
data_df = data_df.fillna(0)
screen_feat = screen_melt.join(data_df, on="prestwick_ID")
screen_feat = screen_feat.join(taxa_ohe, on="taxa_name")
```

NaN to zero, no scaling, no feature filtering, strain one-hots from `OneHotEncoder` (which
orders categories alphabetically, as our reproduction does). `XGBClassifier(**model_config)`
is given only the four searched parameters plus `objective`, `nthread` and `seed`, so there
is no early stopping, no `scale_pos_weight` and no `colsample_bytree` — it stays at its
default 1.0, which is the other half of why `model_3` is deterministic.

## 9. Correction: "unseeded" was imprecise

We have described their search as unseeded. They do set a seed:

```python
model_config["seed"] = np.random.randint(1_000_000, size=1)[0]
```

It is drawn from numpy's global RNG, which they never seed, so the seeds are random and
unrecorded and the run is not reproducible. The practical consequence is what we said, but
the accurate phrasing is "seeds drawn at random and not recorded", not "unseeded". Our
implementation uses `seed = 1000*trial + 10*config + fit`, which is an arbitrary distinct
seed per fit and is equivalent in effect, and irrelevant for the deterministic
configurations.

## 10. New finding: their own search shows the validation/test disconnect

Mean over the five fits of each of their five MolE configurations:

| Model | Configuration | Mean validation | Mean test |
|---|---|---|---|
| model_0 | 1000 / 100 / 0.1 / 0.5 | 0.667996 | 0.714836 |
| model_1 | 1000 / 100 / 0.1 / 0.5 | 0.664931 | 0.716062 |
| model_2 | 500 / 50 / 0.3 / 0.5 | 0.608445 | 0.617028 |
| **model_3** | **1000 / 100 / 0.1 / 1.0** | **0.700966** (best) | 0.779761 |
| model_4 | 30 / 50 / 0.05 / 0.8 | 0.589094 (worst) | **0.780012** (best) |

**The configuration with the worst validation score had the best mean test score.**
model_4's 0.780012 beats the selected model_3's 0.779761. Their reported number is the
second best of their own five by test, and the one their selection rule passed over had the
lowest validation of all.

Spearman correlation between mean validation and mean test over their five configurations
is **-0.10**. We measured -0.125 over the 19 usable configurations in our own re-run. Two
independent searches, the same conclusion: on this split, validation PR-AUC carries
essentially no information about test PR-AUC.

This matters for the paper and for the reply to the collaborator. The validation/test
inversion the reviewers criticised in our Table 1 is not an artefact of our protocol. It is
present in MolE's own published search results, and it is the reason a re-run of their
procedure lands at 0.7146 rather than 0.7798.

Note also that model_4 reaches 0.78 with **30 trees at depth 50 and eta 0.05** — nothing
like the 1000-tree depth-100 winner. Two very different regions of the grid reach the same
test score, which is what you expect when a 120-compound test set is noise-dominated rather
than tracking a real optimum.

## 11. The library versions make no difference; only the tree method does

We had listed the library versions as an unmeasured deviation: they pin Python 3.8,
xgboost 1.6.2, scikit-learn 1.0.2 and pandas 2.0.3 (`environment.yaml`), while our default
environment is Python 3.13, xgboost 3.2.0, scikit-learn 1.8.0 and pandas 3.0.2.

That deviation is now measured, and it is **zero**.

`environment-mole-pinned.yml` rebuilds their four pins exactly (resolving to numpy 1.24.4
and scipy 1.10.1). Running their published configuration there, under `tree_method="exact"`
on CPU:

| | Validation | Test |
|---|---|---|
| Published (their paper) | 0.7009655554 | 0.7797609717 |
| Pinned, xgboost 1.6.2 | 0.7020811721 | 0.7802476928 |
| Ours, xgboost 3.2.0 | 0.7020811721 | 0.7802476928 |

Not merely close. **All 4800 predicted probabilities on the test split are bit-identical
between the two environments**: maximum absolute difference 0.000e+00, 4800 of 4800 pairs
exactly equal. The two summary values differ in the last bit of the test PR-AUC
(...958254 against ...958255), which is floating-point summation order inside
`sklearn.metrics.auc` on different numpy versions, not a difference in the model.

Three consequences.

1. **The version deviation is removed from the list**, by measurement rather than argument.
   The remaining difference between our 0.7802 and their published 0.7798 is +0.000487,
   which is not explained by versions and is most likely their own unrecorded seed.

2. **The expensive `exact` runs do not need the pinned environment.** They can run under
   our normal Python, which matters because Kaggle cannot easily be given Python 3.8.
   The pinned environment stays in the repository as the evidence for this section, not as
   a dependency of any result.

3. **It is not even faster to use theirs.** The same fit took 32.2 minutes under 1.6.2 and
   29.0 minutes under 3.2.0 on the same machine.

So of the four deviations we listed, three are now closed: determinism (their own data),
sampling with replacement (their own data), and library versions (this section). The only
one that moves a number is the tree method, `exact` against `hist`, worth 0.0147.
