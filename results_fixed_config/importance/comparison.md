# Which features carry the gain, and do the models agree

Importances from refits of the MolE + GPT rows under MolE's fixed configuration
(n_estimators = 1000, max_depth = 100, eta = 0.1, subsample = 1.0, exact trees).
Every refit reproduced the original fit's test PR-AUC to within 1e-9, so these
importances describe the models that produced the reported numbers.

`total_gain` is the sum of loss reduction over every split on a feature; `share`
is a feature's fraction of the model's total gain.

## Where the gain goes, by block

| Row | Test per-strain | strain share | MolE share | GPT share | GPT features | GPT used | GPT share per feature | MolE share per feature |
|---|---|---|---|---|---|---|---|---|
| MolE + GPT-4o-mini | 0.7890 | 17.1% | 81.5% | 1.4% | 38 | 35 | 0.036% | 0.082% |
| MolE + GPT-4.1-mini | 0.7804 | 17.1% | 79.7% | 3.2% | 123 | 99 | 0.026% | 0.080% |
| MolE + GPT-4o | 0.7729 | 17.2% | 80.6% | 2.1% | 266 | 61 | 0.008% | 0.081% |
| MolE + GPT-4.1 | 0.7327 | 17.5% | 68.4% | 14.1% | 196 | 158 | 0.072% | 0.068% |
| MolE + GPT-5.1 | 0.6520 | 17.1% | 61.9% | 21.0% | 509 | 467 | 0.041% | 0.062% |
| MolE + GPT-5.2 | 0.7641 | 17.3% | 72.3% | 10.4% | 218 | 199 | 0.048% | 0.072% |

`share per feature` divides a block's share of gain by the number of features in
it, so the blocks can be compared without the wider block winning automatically.

## Do the six models rely on the same MolE dimensions?

All six rows contain the same 1,000 MolE dimensions, so this is a direct
comparison. Spearman is over every MolE dimension's total gain; the overlap is
on each row's top 20.

| Row A | Row B | Spearman | Top-20 shared | Jaccard |
|---|---|---|---|---|
| MolE + GPT-4o-mini | MolE + GPT-4.1-mini | 0.916 | 18/20 | 0.818 |
| MolE + GPT-4o-mini | MolE + GPT-4o | 0.928 | 20/20 | 1.000 |
| MolE + GPT-4o-mini | MolE + GPT-4.1 | 0.789 | 3/20 | 0.081 |
| MolE + GPT-4o-mini | MolE + GPT-5.1 | 0.809 | 4/20 | 0.111 |
| MolE + GPT-4o-mini | MolE + GPT-5.2 | 0.863 | 14/20 | 0.538 |
| MolE + GPT-4.1-mini | MolE + GPT-4o | 0.908 | 18/20 | 0.818 |
| MolE + GPT-4.1-mini | MolE + GPT-4.1 | 0.778 | 3/20 | 0.081 |
| MolE + GPT-4.1-mini | MolE + GPT-5.1 | 0.798 | 4/20 | 0.111 |
| MolE + GPT-4.1-mini | MolE + GPT-5.2 | 0.872 | 13/20 | 0.481 |
| MolE + GPT-4o | MolE + GPT-4.1 | 0.782 | 3/20 | 0.081 |
| MolE + GPT-4o | MolE + GPT-5.1 | 0.805 | 4/20 | 0.111 |
| MolE + GPT-4o | MolE + GPT-5.2 | 0.865 | 14/20 | 0.538 |
| MolE + GPT-4.1 | MolE + GPT-5.1 | 0.781 | 2/20 | 0.053 |
| MolE + GPT-4.1 | MolE + GPT-5.2 | 0.783 | 3/20 | 0.081 |
| MolE + GPT-5.1 | MolE + GPT-5.2 | 0.810 | 3/20 | 0.081 |

Spearman range 0.778 to 0.928 (median 0.809); top-20 Jaccard 0.053 to 1.000 (median 0.111).

How many of the six rows a MolE dimension reaches the top 20 of:

| Rows | MolE dimensions |
|---|---|
| 6 of 6 | 1 |
| 5 of 6 | 4 |
| 4 of 6 | 9 |
| 3 of 6 | 5 |
| 2 of 6 | 2 |
| 1 of 6 | 39 |

## Top features per row

**MolE + GPT-4o-mini** (test per-strain 0.7890)

| Feature | Block | Share | total_gain | splits |
|---|---|---|---|---|
| `mole_260` | mole | 8.23% | 11271.7 | 426 |
| `mole_228` | mole | 6.11% | 8364.9 | 271 |
| `mole_726` | mole | 3.11% | 4259.5 | 81 |
| `mole_930` | mole | 2.50% | 3430.0 | 84 |
| `mole_0` | mole | 1.55% | 2126.3 | 4519 |
| `mole_68` | mole | 1.49% | 2046.8 | 275 |
| `mole_778` | mole | 1.38% | 1888.0 | 63 |
| `mole_758` | mole | 1.35% | 1852.5 | 231 |
| `mole_207` | mole | 1.23% | 1691.0 | 51 |
| `mole_172` | mole | 1.22% | 1677.2 | 25 |

Highest-gain GPT descriptors: `gpt_num_bonds` (0.56%), `gpt_solubility` (0.09%), `gpt_molecular_weight` (0.08%), `gpt_inhibition_constant_estimate` (0.07%), `gpt_binding_affinity_estimate` (0.05%)

**MolE + GPT-4.1-mini** (test per-strain 0.7804)

| Feature | Block | Share | total_gain | splits |
|---|---|---|---|---|
| `mole_260` | mole | 7.82% | 10712.5 | 330 |
| `mole_228` | mole | 5.86% | 8022.4 | 231 |
| `mole_726` | mole | 2.90% | 3971.2 | 70 |
| `mole_930` | mole | 2.44% | 3340.0 | 95 |
| `mole_778` | mole | 1.56% | 2140.8 | 63 |
| `mole_0` | mole | 1.53% | 2092.4 | 4576 |
| `gpt_molecular_weight` | gpt | 1.50% | 2056.1 | 273 |
| `mole_172` | mole | 1.45% | 1983.7 | 31 |
| `mole_68` | mole | 1.27% | 1739.9 | 299 |
| `mole_758` | mole | 1.26% | 1725.9 | 219 |

Highest-gain GPT descriptors: `gpt_molecular_weight` (1.50%), `gpt_logp` (0.29%), `gpt_topological_polar_surface_area` (0.24%), `gpt_num_ring_hydrogens` (0.07%), `gpt_num_nonaromatic_nitrogens` (0.06%)

**MolE + GPT-4o** (test per-strain 0.7729)

| Feature | Block | Share | total_gain | splits |
|---|---|---|---|---|
| `mole_260` | mole | 7.46% | 10230.5 | 384 |
| `mole_228` | mole | 6.55% | 8984.2 | 236 |
| `mole_726` | mole | 3.16% | 4330.7 | 73 |
| `mole_930` | mole | 1.90% | 2611.9 | 97 |
| `mole_68` | mole | 1.74% | 2382.2 | 259 |
| `mole_207` | mole | 1.44% | 1968.6 | 51 |
| `mole_0` | mole | 1.40% | 1917.9 | 4433 |
| `mole_758` | mole | 1.33% | 1819.1 | 235 |
| `gpt_molecular_weight` | gpt | 1.30% | 1783.7 | 287 |
| `mole_211` | mole | 1.26% | 1730.7 | 118 |

Highest-gain GPT descriptors: `gpt_molecular_weight` (1.30%), `gpt_logp` (0.10%), `gpt_num_hydrophilic_groups` (0.07%), `gpt_num_hydrophobic_groups` (0.07%), `gpt_num_primary_carbons` (0.04%)

**MolE + GPT-4.1** (test per-strain 0.7327)

| Feature | Block | Share | total_gain | splits |
|---|---|---|---|---|
| `gpt_num_brenk_alerts` | gpt | 10.40% | 14245.1 | 92 |
| `mole_228` | mole | 4.93% | 6750.9 | 222 |
| `mole_531` | mole | 2.96% | 4053.8 | 91 |
| `mole_759` | mole | 2.65% | 3628.1 | 169 |
| `mole_818` | mole | 2.50% | 3419.1 | 228 |
| `mole_293` | mole | 2.30% | 3155.6 | 112 |
| `mole_68` | mole | 1.76% | 2404.6 | 261 |
| `mole_467` | mole | 1.61% | 2200.3 | 193 |
| `mole_466` | mole | 1.56% | 2141.9 | 207 |
| `mole_905` | mole | 1.31% | 1791.6 | 306 |

Highest-gain GPT descriptors: `gpt_num_brenk_alerts` (10.40%), `gpt_molecular_weight` (0.40%), `gpt_topological_polar_surface_area` (0.37%), `gpt_num_sugar_like_features` (0.28%), `gpt_exact_mass` (0.28%)

**MolE + GPT-5.1** (test per-strain 0.6520)

| Feature | Block | Share | total_gain | splits |
|---|---|---|---|---|
| `gpt_chelation_potential_index` | gpt | 8.92% | 12224.4 | 54 |
| `mole_153` | mole | 4.72% | 6471.2 | 145 |
| `mole_930` | mole | 4.01% | 5501.5 | 110 |
| `mole_409` | mole | 2.78% | 3808.0 | 238 |
| `gpt_metal_binding_site_count_soft` | gpt | 2.14% | 2933.5 | 61 |
| `mole_0` | mole | 2.11% | 2887.5 | 4438 |
| `mole_297` | mole | 1.34% | 1830.9 | 103 |
| `mole_680` | mole | 1.32% | 1806.4 | 186 |
| `mole_474` | mole | 1.23% | 1686.4 | 92 |
| `mole_105` | mole | 1.21% | 1659.0 | 230 |

Highest-gain GPT descriptors: `gpt_chelation_potential_index` (8.92%), `gpt_metal_binding_site_count_soft` (2.14%), `gpt_logd_pH_5_5_estimate` (0.96%), `gpt_num_c_exocyclic` (0.60%), `gpt_num_c_sp2` (0.56%)

**MolE + GPT-5.2** (test per-strain 0.7641)

| Feature | Block | Share | total_gain | splits |
|---|---|---|---|---|
| `mole_228` | mole | 6.45% | 8846.0 | 235 |
| `mole_260` | mole | 4.43% | 6077.9 | 311 |
| `gpt_enzyme_active_site_mimicry_score_est` | gpt | 3.36% | 4604.5 | 39 |
| `mole_68` | mole | 1.83% | 2504.3 | 244 |
| `mole_564` | mole | 1.79% | 2449.4 | 193 |
| `mole_930` | mole | 1.77% | 2428.6 | 75 |
| `mole_207` | mole | 1.40% | 1914.8 | 49 |
| `mole_211` | mole | 1.28% | 1759.3 | 116 |
| `mole_758` | mole | 1.28% | 1754.4 | 198 |
| `mole_0` | mole | 1.13% | 1555.0 | 4471 |

Highest-gain GPT descriptors: `gpt_enzyme_active_site_mimicry_score_est` (3.36%), `gpt_pyrimidinone_like_score_est` (0.81%), `gpt_desolvation_penalty_est` (0.66%), `gpt_cyp_inhibition_risk_est` (0.65%), `gpt_molecular_weight` (0.46%)

## Caveats

1. **Gain is unstable for correlated features.** The MolE dimensions are a learned
   embedding and are correlated with each other, so gain spread between two
   near-duplicate dimensions is arbitrary. Rankings of individual dimensions should
   be read as indicative; block-level shares are far more robust.
2. **One deterministic fit per row, so no error bars on any importance.**
3. **GPT vocabularies barely overlap across models** (maximum pairwise Jaccard
   0.119 exact, from the earlier overlap analysis), so the GPT blocks cannot be
   compared feature by feature across rows. Only the block's share is comparable.
4. **MolE alone was not refitted**, so this cannot say whether adding GPT features
   displaces MolE dimensions that a GPT-free model would have used. That needs one
   further 41-minute fit.
