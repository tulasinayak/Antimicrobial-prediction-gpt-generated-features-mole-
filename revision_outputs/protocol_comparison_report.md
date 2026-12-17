# MolE's hyperparameter search, ours, and why ours scores lower

Internal report. Every claim about MolE points at the file and cell it comes from, in the
repository named in their Code availability statement,
`https://github.com/rolayoalarcon/mole_antimicrobial_potential`, cloned at the current
`main`. Paths below are relative to that clone.

---

## 1. Their search, exactly as their code defines it

### 1.1 The grid

`workflow/02.model_training.ipynb`, cell 7:

```python
XGB_PARAMS = {"nthread": 20,
              "n_estimators":[30, 100, 300, 500, 1000],
              "max_depth": [5, 10, 50, 100],
              "eta":[0.3, 0.1, 0.05, 1],
              "subsample": [0.3, 0.5, 0.8, 1.0],
              "objective": "binary:logistic"}
```

5 x 4 x 4 x 4 = **320 configurations**. `nthread` and `objective` are fixed, not searched.

### 1.2 How a configuration is drawn

`workflow/02.model_training.ipynb`, cell 9:

```python
def select_params(original_config):
    model_config = original_config.copy()
    for key, value in model_config.items():
        if type(value) == list:
            model_config[key] = random.choice(value)
        elif type(value) == dict:
            model_config[key] = select_params(value)
    return model_config
```

One independent `random.choice` per list-valued key, **with replacement**, using Python's
global `random`. Because it walks the dictionary in insertion order and skips non-lists,
the draw order is n_estimators, max_depth, eta, subsample. That order is load-bearing: it
fixes the random sequence, and our implementation uses the same order.

### 1.3 How many configurations and fits

`workflow/02.model_training.ipynb`, cell 11:

```python
def eval_models(dataset_representation, n_train = 1, n_models = 1, ...):
    ...
    for m in range(n_models):
        model_config = select_params(classifier_params_copy)
        for t in range(n_train):
            model_config["seed"] = np.random.randint(1_000_000, size=1)[0]
            base_estimator = XGBClassifier(**model_config)
            base_estimator.fit(X=X_train, y=y_train)
```

and cell 13 calls it with no arguments:

```python
results = eval_models(dataset_representation=representation)
```

**Discrepancy.** As committed, that runs `n_models = 1, n_train = 1`: one configuration,
one fit. But `data/02.model_training/strain_performance.tsv.gz` holds 25 rows per
representation, 5 distinct `model` values x 5 `train` values. So they ran it with other
arguments and committed the defaults. Their repository as checked out cannot reproduce
their own results file. We matched the data, which is what produced the published numbers.

**Seeds.** `model_config["seed"] = np.random.randint(1_000_000, size=1)[0]` draws from
numpy's global RNG, which is never seeded anywhere in the notebook. The seeds are therefore
random and unrecorded, and their run is not reproducible fit by fit.

### 1.4 How the winner is chosen

`workflow/03.model_evaluation.ipynb`, cell 5:

```python
performance_avgs = performance_df.groupby("experiment_id")["validation_prauc"].mean()
...
mole_performance = mole_performance[
    mole_performance["validation_prauc"] == mole_performance["validation_prauc"].max()]
```

Mean validation PR-AUC over a configuration's fits, then the maximum per representation.

### 1.5 The metric

`workflow/02.model_training.ipynb`, cell 9:

```python
pr, rec, _ = precision_recall_curve(y_true, y_score[:, 1])
out_dict = {f"{split_name}_auroc": roc_auc_score(...),
            f"{split_name}_prauc": auc(rec, pr),
            f"{split_name}_f1": f1_score(...)}
```

`auc(rec, pr)`, trapezoidal, over the whole stacked compound-strain vector with no
per-strain grouping. This is pooled PR-AUC, not average precision. **Table 5's "pooled test
PR-AUC" label is therefore correct and needs no change.**

### 1.6 Preprocessing

`workflow/02.model_training.ipynb`, cell 9, inside `get_split`:

```python
data_df.columns = [str(c) for c in data_df.columns]
data_df = data_df.fillna(0)
screen_feat = screen_melt.join(data_df, on="prestwick_ID")
screen_feat = screen_feat.join(taxa_ohe, on="taxa_name")
```

and `prep_ohe` uses `OneHotEncoder(sparse=False)`, which orders categories alphabetically.

Missing values to zero, no scaling, no feature filtering, no missingness indicators,
40 alphabetical strain one-hots. `XGBClassifier(**model_config)` receives only the four
searched parameters plus `objective`, `nthread` and `seed`, so there is **no early
stopping, no `scale_pos_weight`, and no `colsample_bytree`** (left at its default 1.0).

---

## 2. Ours, side by side

| | MolE | Ours (common protocol) |
|---|---|---|
| Split | committed `maier_scaffold_split.tsv.gz`, 957/120/120 | identical |
| n_estimators | {30, 100, 300, 500, 1000} | 3000 rounds with early stopping |
| max_depth | {5, 10, 50, 100} | **{5, 8, 10}** |
| eta | {0.3, 0.1, 0.05, 1} | {0.10, 0.05, 0.03} |
| subsample | {0.3, 0.5, 0.8, 1.0} | {0.5, 0.8, 1.0} |
| colsample_bytree | not searched, stays 1.0 | {0.5, 0.8, 1.0} |
| min_child_weight | not searched | {1, 5} |
| gamma | not searched | {0, 0.1} |
| Grid size | 320 | 486 |
| Draws per trial | 5 | 5 |
| Fits per configuration | 5 | 5 |
| Selection | mean validation PR-AUC | mean validation per-strain AP |
| Early stopping | none | 300 rounds on validation |
| Class weighting | none | `scale_pos_weight` from the train ratio |
| Scaling | none | median impute + indicators + StandardScaler |
| Feature filter | none | drop columns nonzero in <1% of train compounds |
| Tree method | `exact` (xgboost 1.6.2 chose it) | `hist`, `max_bin` 512 |
| Metric reported | pooled `auc(rec, pr)` | per-strain mean AP, pooled also recorded |
| Seeds | random, unrecorded | fixed per trial |

**The one difference that matters most:** our `max_depth` caps at 10. Their winner is depth
100. Our protocol cannot reach their configuration at any budget. That alone explains why
Table 1's MolE row cannot match 0.7798 and is worth one sentence in the paper.

---

## 3. What we got

### 3.1 Their configuration, used directly

`scripts/reproduce_mole_original.py`, `results/mole_original_protocol/`:

| | Validation | Test | r vs their released per-pair probabilities |
|---|---|---|---|
| Published | 0.7010 | 0.7798 | |
| Ours, `exact` | 0.7021 | **0.7802** | 0.998 |
| Ours, `hist` | 0.6905 | 0.7655 | 0.968 |

Clean reproduction. The `hist` row exists because CUDA has no `exact`; the offset is 0.0147.

### 3.2 Their search, re-run five times

`scripts/run_mole_protocol_search.py`, `results/mole_protocol_trials_table1/`, GPU `hist`:

| Representation | Validation | Test | vs MolE | Wins | p |
|---|---|---|---|---|---|
| MolE + GPT-5.2 | 0.6838 ± 0.0098 | **0.7361 ± 0.0291** | +0.0216 | 4/5 | 0.223 |
| MolE + GPT-4.1-mini | 0.6898 ± 0.0092 | 0.7183 ± 0.0268 | +0.0037 | 3/5 | 0.677 |
| MolE + RDKit | 0.6987 ± 0.0164 | 0.7147 ± 0.0264 | +0.0001 | 2/5 | 0.985 |
| MolE | 0.6832 ± 0.0061 | 0.7146 ± 0.0211 | — | — | — |
| MolE + GPT-4o-mini | 0.6843 ± 0.0057 | 0.7144 ± 0.0371 | −0.0002 | 2/5 | 0.990 |
| RDKit descriptors | 0.6723 ± 0.0062 | 0.7079 ± 0.0207 | −0.0066 | 2/5 | 0.536 |
| MolE + GPT-4o | 0.6834 ± 0.0113 | 0.6982 ± 0.0352 | −0.0164 | 1/5 | 0.334 |
| MolE + GPT-4.1 | 0.6824 ± 0.0153 | 0.6886 ± 0.0293 | −0.0260 | 0/5 | **0.0096** |
| MolE + GPT-5.1 | 0.6981 ± 0.0211 | 0.6315 ± 0.0131 | −0.0830 | 0/5 | **0.0001** |

MolE + GPT-5.2 beats RDKit by +0.0282 in 5 of 5 trials, p = 0.0069.

### 3.3 Their configuration applied to every representation

`scripts/run_fixed_config.py`, `results_fixed_config/`, `exact`, no search, deterministic:

| Representation | Validation | Test |
|---|---|---|
| MolE + GPT-4o-mini | 0.6854 | 0.7808 |
| MolE | 0.7021 | 0.7802 |
| MolE + GPT-4.1-mini | 0.6882 | 0.7684 |
| MolE + GPT-4o | 0.6858 | 0.7626 |
| MolE + GPT-5.2 | 0.6836 | 0.7579 |
| MolE + RDKit | 0.6854 | 0.7393 |
| MolE + GPT-4.1 | 0.6846 | 0.7219 |
| RDKit descriptors | 0.6500 | 0.7013 |
| MolE + GPT-5.1 | 0.7137 | 0.6434 |

---

## 4. Why ours is lower: the decomposition

| | Value | Lost | Cause |
|---|---|---|---|
| Published, their config, `exact` | 0.7798 | | |
| Same config, `hist` | 0.7655 | −0.0142 | tree method, CUDA has no `exact` |
| Best config in our 25 draws, picked on test | 0.7436 | −0.0219 | their config was never drawn |
| What the protocol reports | 0.7146 | −0.0291 | validation picks the wrong one |

### 4.1 Their configuration was never drawn, and that is normal

320 configurations, 5 drawn per trial:

```
P(a single draw is their winner)        1/320 = 0.00313
P(drawn in one trial)                   1.55%
P(drawn across all 25 draws)            7.5%
P(NOT drawn across 25 draws)            92.5%
trials needed for a 50% chance          44
```

Only 1 of our 25 draws matched even 3 of its 4 values. Their published result rests on a
1-in-320 draw that came up for them and not for us.

### 4.2 The search does not reject it, it never sees it

Their configuration scores validation 0.69049 on the `hist` path
(`results/mole_original_protocol/summary_hist_xgb3.2.0.json`). Every configuration our
search selected scored lower:

| Trial | Selected | Its validation | Theirs | Margin |
|---|---|---|---|---|
| 0 | 500 / 100 / 0.3 / 0.8 | 0.6749 | 0.6905 | +0.0156 |
| 1 | 500 / 100 / 0.3 / 1.0 | 0.6885 | 0.6905 | +0.0020 |
| 2 | 1000 / 5 / 0.1 / 1.0 | 0.6895 | 0.6905 | +0.0010 |
| 3 | 300 / 10 / 0.1 / 1.0 | 0.6835 | 0.6905 | +0.0070 |
| 4 | 100 / 50 / 0.3 / 1.0 | 0.6798 | 0.6905 | +0.0107 |

Trials 0, 3 and 4 would have switched comfortably. Trials 1 and 2 are within the CPU/GPU
`hist` difference and need one GPU fit to call.

### 4.3 Validation cannot rank the configurations it does see

Over our 25 configurations, Spearman(validation, test) = +0.42 (p = 0.037). But that is
produced entirely by the six `eta = 1` draws, which are bad on both and correctly rejected.
**Among the 19 configurations actually in contention, Spearman = −0.125 (p = 0.61).**

The mechanism is measurable. Validation varies across a configuration's 5 fits with a mean
SD of 0.0357, so the 5-fit mean has SE 0.0160 and a two-configuration comparison carries
noise of 0.0226. The gap between best and second-best averages **0.0067**. The selector is
3.4x noisier than the signal. In trials 0 and 3 the winning margin is under 0.0025.

**The same thing is visible in MolE's own data.** From
`data/02.model_training/strain_performance.tsv.gz`, their five MolE configurations:

| Model | Configuration | Mean validation | Mean test |
|---|---|---|---|
| model_0 | 1000 / 100 / 0.1 / 0.5 | 0.667996 | 0.714836 |
| model_1 | 1000 / 100 / 0.1 / 0.5 | 0.664931 | 0.716062 |
| model_2 | 500 / 50 / 0.3 / 0.5 | 0.608445 | 0.617028 |
| **model_3** (selected) | **1000 / 100 / 0.1 / 1.0** | **0.700966** | 0.779761 |
| model_4 | 30 / 50 / 0.05 / 0.8 | 0.589094 | **0.780012** |

The configuration with the **worst** validation had the **best** mean test, above the one
they published. Spearman over their five is **−0.10**, against our −0.125. Two independent
searches, same conclusion. Note also that model_0 and model_1 drew the same configuration,
so their "five" draws were four distinct ones.

### 4.4 No better selection rule exists on this data

Tested retrospectively on the 125 MolE fits
(`revision_outputs/data/selection_rules_mole_only.csv`):

| Selection rule | Test | vs ours |
|---|---|---|
| mean validation PR-AUC (ours = theirs) | 0.7146 | — |
| mean validation AP | 0.7146 | +0.0000 |
| median validation over the 5 fits | 0.7073 | −0.0073 |
| best single validation fit | 0.7144 | −0.0002 |
| worst single validation fit (maximin) | 0.7146 | +0.0000 |
| mean minus SD (risk-adjusted) | 0.7155 | +0.0010 |
| mean validation, after dropping eta = 1 | 0.7146 | +0.0000 |
| mean validation, deterministic configs only | 0.7146 | +0.0000 |
| biggest model, validation never consulted | 0.5612 | −0.1533 |
| **ORACLE, best on test** | **0.7436** | **+0.0291** |

Nothing recovers the 0.029. Reweighting, re-aggregating or filtering the same validation
numbers changes nothing, because the problem is that the numbers themselves are too noisy.

**Validation is not useless, it is saturated.** Picking at random among the 5 drawn
configurations gives 0.6442 ± 0.0624; validation-based selection reaches 0.7146, the 82nd
percentile of random picking, +0.070 over chance. It separates workable configurations from
broken ones and then stops. The remaining 0.029 needs *less noisy validation estimates*,
not a cleverer rule: more fits per configuration (SE falls as 1/sqrt(n), so 20 fits halves
it to 0.008, comparable to the 0.0067 signal) or a larger validation set.

---

## 5. Three sentences for the collaborator

1. Their configuration reproduces exactly: 0.7802 against the published 0.7798, correlation
   0.998 with their released per-pair probabilities. There is no failure to reproduce.
2. Re-running their search gives 0.7146 because their configuration appears with
   probability 7.5% over 25 draws and did not appear, and because validation PR-AUC cannot
   rank the configurations that did: rank correlation with test is −0.13 among usable ones
   in our run and −0.10 across their own five.
3. Their published number also has no standard deviation by construction, since
   `subsample = 1.0` and `colsample_bytree = 1.0` make the fit deterministic. Their own file
   shows all five fits of model_3 identical to the last digit.
