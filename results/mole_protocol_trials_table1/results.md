# Table 1 under MolE's original protocol, all nine representations, five trials

Source: Kaggle GPU run of `scripts/run_mole_protocol_search.py --rows <9 rows> --trials 0,1,2,3,4
--device cuda`. Aggregate as returned by `--aggregate_only`; `table_mole_protocol.csv` alongside.

Protocol, exactly as in MolE's code: five configurations drawn per trial with `random.Random(k)`
from MolE's space (n_estimators 30-1000, max_depth 5-100, eta 0.05-1, subsample 0.3-1), shared by
every row so the rows are paired within a trial; five fits each; selection on mean validation
PR-AUC; raw features with NaN set to 0, no scaling, no early stopping, no class weighting;
pooled PR-AUC = `auc(recall, precision)`. Tree method `hist` (CUDA supports no `exact`), so these
are not comparable with the `exact` figures in `results_fixed_config/`; on MolE alone the two
differ by 0.0147.

## Main table (pooled test PR-AUC, mean +/- sd over five trials)

| Representation | Val | Test | Test range | vs MolE | Wins | p |
|---|---|---|---|---|---|---|
| MolE + GPT-5.2 | 0.6838 +/- 0.0098 | **0.7361 +/- 0.0291** | 0.7020-0.7679 | +0.0216 | 4/5 | 0.223 |
| MolE + GPT-4.1-mini | 0.6898 +/- 0.0092 | 0.7183 +/- 0.0268 | 0.6961-0.7642 | +0.0037 | 3/5 | 0.677 |
| MolE + RDKit | **0.6987 +/- 0.0164** | 0.7147 +/- 0.0264 | 0.6895-0.7567 | +0.0001 | 2/5 | 0.985 |
| MolE | 0.6832 +/- 0.0061 | 0.7146 +/- 0.0211 | 0.6948-0.7395 | -- | -- | -- |
| MolE + GPT-4o-mini | 0.6843 +/- 0.0057 | 0.7144 +/- 0.0371 | 0.6900-0.7780 | -0.0002 | 2/5 | 0.990 |
| RDKit descriptors | 0.6723 +/- 0.0062 | 0.7079 +/- 0.0207 | 0.6788-0.7349 | -0.0066 | 2/5 | 0.536 |
| MolE + GPT-4o | 0.6834 +/- 0.0113 | 0.6982 +/- 0.0352 | 0.6722-0.7602 | -0.0164 | 1/5 | 0.334 |
| MolE + GPT-4.1 | 0.6824 +/- 0.0153 | 0.6886 +/- 0.0293 | 0.6570-0.7281 | -0.0260 | 0/5 | **0.0096** |
| MolE + GPT-5.1 | 0.6981 +/- 0.0211 | 0.6315 +/- 0.0131 | 0.6135-0.6468 | -0.0830 | 0/5 | **7.4e-05** |

MolE (published, exact, its own configuration): val 0.7010, test 0.7797.

## Reproducibility

Three rows overlap the earlier four-row run in `results/mole_protocol_trials/`. All six
aggregate statistics (val mean/sd, test mean/sd/min/max) are **bit-identical** for
`mole_only`, `rdkit_only` and `mole_plus_gpt-5.2`. The six new rows are therefore directly
comparable with the MolE-protocol numbers already in the paper.

## What it changes

1. **Nothing beats MolE significantly.** GPT-5.2 is the only row ahead by a visible margin
   (+0.0216, 4/5 trials) and it is not significant at n = 5 (p = 0.223). The two significant
   results are both losses: GPT-4.1 (-0.0260, p = 0.0096) and GPT-5.1 (-0.0830, p = 7.4e-05).
2. **MolE is no longer behind RDKit.** 0.7146 against 0.7079, 2/5 wins, p = 0.536: a tie.
   Under our protocol RDKit led MolE by 0.017. The collaborator's objection does not survive
   their own protocol.
3. **The validation/test inversion survives MolE's protocol.** GPT-5.1 has the second highest
   validation of the nine rows (0.6981) and the lowest test by a wide margin (0.6315).
   Spearman(val, test) across the nine rows is +0.25 (p = 0.52), i.e. validation ranking carries
   almost no information about test ranking. This is a property of the 120-compound scaffold
   split, not of our protocol, which answers the reviewers directly.
4. **The protocol is not uniformly kinder.** Seven of nine rows score higher under MolE's
   protocol, but GPT-4.1 (-0.0006) and GPT-5.1 (-0.0124) do not. So "all results are better"
   is false, by 2 rows out of 9.

| | MolE proto | Ours (pooled) | delta |
|---|---|---|---|
| MolE + GPT-4.1-mini | 0.7183 | 0.6751 | +0.0432 |
| MolE | 0.7146 | 0.6734 | +0.0412 |
| MolE + GPT-4o-mini | 0.7144 | 0.6745 | +0.0399 |
| MolE + RDKit | 0.7147 | 0.6809 | +0.0338 |
| MolE + GPT-5.2 | 0.7361 | 0.7055 | +0.0306 |
| RDKit descriptors | 0.7079 | 0.6905 | +0.0174 |
| MolE + GPT-4o | 0.6982 | 0.6845 | +0.0137 |
| MolE + GPT-4.1 | 0.6886 | 0.6892 | -0.0006 |
| MolE + GPT-5.1 | 0.6315 | 0.6439 | -0.0124 |

## Paired differences (pooled test PR-AUC, 5 trials, shared configurations)

From `selected_per_trial.csv`, which reproduces every aggregate statistic above exactly.
`paired_tests.csv` alongside. p is a paired t-test; Wilcoxon cannot go below 0.0625 at n = 5.

| Representation | Test | vs MolE | Wins | p | vs RDKit | Wins | p |
|---|---|---|---|---|---|---|---|
| MolE + GPT-5.2 | **0.7361 +/- 0.0291** | +0.0216 | 4/5 | 0.223 | **+0.0282** | **5/5** | **0.0069** |
| MolE + GPT-4.1-mini | 0.7183 +/- 0.0268 | +0.0037 | 3/5 | 0.677 | +0.0104 | 4/5 | 0.225 |
| MolE + RDKit | 0.7147 +/- 0.0264 | +0.0001 | 2/5 | 0.985 | +0.0068 | 3/5 | 0.529 |
| MolE | 0.7146 +/- 0.0211 | -- | -- | -- | +0.0066 | 3/5 | 0.536 |
| MolE + GPT-4o-mini | 0.7144 +/- 0.0371 | -0.0002 | 2/5 | 0.990 | +0.0064 | 2/5 | 0.676 |
| RDKit descriptors | 0.7079 +/- 0.0207 | -0.0066 | 2/5 | 0.536 | -- | -- | -- |
| MolE + GPT-4o | 0.6982 +/- 0.0352 | -0.0164 | 1/5 | 0.334 | -0.0098 | 2/5 | 0.441 |
| MolE + GPT-4.1 | 0.6886 +/- 0.0293 | -0.0260 | 0/5 | **0.0096** | -0.0194 | 1/5 | 0.097 |
| MolE + GPT-5.1 | 0.6315 +/- 0.0131 | -0.0830 | 0/5 | **0.0001** | -0.0764 | 0/5 | **0.0002** |

**MolE + GPT-5.2 vs RDKit is +0.0282, 5/5 trials, p = 0.0069.** That is the same number the paper's
`tab:protocol` already reports (+0.028, p = 0.007), now with all nine rows in the comparison rather
than four, and GPT-5.2 is the only representation that beats RDKit significantly. No row beats MolE
significantly. The significant results against MolE are both losses, GPT-4.1 and GPT-5.1.

With a Bonferroni correction over the 8 comparisons in each column, the surviving results are
GPT-5.1 (both columns) and GPT-5.2 vs RDKit at the 0.05/8 = 0.00625 threshold is just missed
(0.0069), so the honest statement is that GPT-5.2's advantage over RDKit is nominally significant
and borderline after correction.

## Missing

`fits.csv` (1125 rows, every individual fit) is not in this folder. Copy it from the Kaggle
output zip if the per-fit distribution is needed, for example the span of test PR-AUC across
all fits of a row. Everything in this file comes from `selected_per_trial.csv`, which is here.
