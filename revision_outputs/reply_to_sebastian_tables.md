Draft message to accompany the three tables. Send this one first, before the plan
message. Context: his A and B were asked against the older per-strain AP table, and
he has not seen these three yet.

---

Hi Sebastian,

Before I answer A and B properly, some newer results you haven't seen, because they change
what we are arguing about. Your B pushed towards fixing the hyperparameters and taking the
variance somewhere else. I had already gone part of the way: these three tables drop the
search entirely and use your published configuration for every representation. With
subsample and colsample_bytree both at 1.0 the fit uses no randomness, so every repeat is
bit-identical and there is no standard deviation to report. That is why nothing here has a
plus or minus. The table you were asking about is the older per-strain AP one, and I will
answer that separately.

All three tables use MolE's published configuration (1000 trees, depth 100, eta 0.1, subsample 1.0) with
tree_method=exact on CPU, on your committed scaffold split. Our reproduction of your MolE
row is 0.7802 against your published 0.7798.

**Table 1.** I applied your winning configuration to every representation rather than
searching per method. The surprise is MolE + GPT-4o-mini at 0.7808, essentially identical
to MolE's 0.7802. I would not call that a win: the difference is +0.0005 and a paired
bootstrap over the 120 test compounds gives p = 0.92. The right reading is that adding
GPT-4o-mini's 38 descriptors changed nothing at all.

The attribution says why. In that model the GPT block accounts for 1.35% of total gain
against MolE's 81.5%, no GPT feature appears in the top 10, and the best one ranks 29th.
The model is MolE with some inert columns attached.

**Table 2.** Since test score alone was not telling us whether the GPT features were being
used, I ranked the six rows by how much the fitted model actually relies on them: the
number of GPT features in the overall top 10, tie-broken by the GPT share of total gain.
GPT-5.1 comes first, with 2 features in the top 10 and 20.96% of total gain.

The important part is the last column rather than the ranking itself. It is almost the
exact inverse of Table 1. Spearman between GPT gain share and test PR-AUC is -0.943
(p = 0.005). GPT-5.1 leans on its GPT features more than any other row and is also the
worst performer in Table 1 at 0.6434; GPT-4o-mini ignores them and ties MolE. So this is
not a better leaderboard, it is a negative result: across these six representations, no
model both uses the GPT descriptors and predicts well. Whenever the GPT features get used,
performance drops.

**Table 3.** I also ran each representation on its own, with no MolE features, under the
same configuration. I added a floor control: with only the 40 strain one-hot columns and no
compound features at all, the model scores 0.2241. Every GPT block lands between 0.57 and
0.67, so the descriptors do carry real signal and are not noise.

Your reading is right that GPT-5.2 at 0.6706 stays in reach of RDKit at 0.7013. The paired
bootstrap puts that difference at -0.031, 95% CI [-0.111, +0.054], p = 0.47, so the two are
not separable here. GPT-4.1 is the same story (p = 0.44). I would phrase it as "not shown
to be worse than RDKit" rather than "equal to RDKit", since 120 test compounds cannot
resolve a 0.03 gap in either direction.

One more thing in Table 3 worth noting: descriptor count does not predict quality at all.
GPT-5.1 produces 509 numeric descriptors, the most of any model, and finishes last at
0.5735. GPT-4o-mini produces 38 and beats it. Spearman between descriptor count and test
score is -0.09 (p = 0.87).

A caveat I should state on all three tables: 1000 trees at depth 100 is your configuration,
chosen for MolE's 1040 features, and it is heavily overpowered on 78 or 138 columns. Every
row gets the same treatment so the comparison is internally consistent, but a weak solo
number is partly a statement about the configuration rather than about the descriptors.
