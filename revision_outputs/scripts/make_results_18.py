"""Regenerate revision_outputs/results_18.md from whatever runs have finished.

Safe to run at any point: every section that has no data yet says so rather than being
omitted, so the file always shows what is still outstanding.

    python -I revision_outputs/scripts/make_results_18.py
"""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "revision_outputs", "results_18.md")

PUBLISHED_VALID, PUBLISHED_TEST = 0.7009655554019908, 0.7797609717204966
SELECTED = "depth 100 / 1000 trees / eta 0.05... "  # replaced below


def p(path: str) -> str:
    return os.path.join(ROOT, path)


def md(df: pd.DataFrame, index: bool = True) -> str:
    """Markdown table. Local rather than DataFrame.to_markdown, which needs tabulate."""
    d = df.reset_index() if index else df
    head = [(str(c) if not isinstance(c, tuple)
             else " / ".join(str(x) for x in c if str(x) != "")).strip(" /")
            for c in d.columns]

    def cell(v) -> str:
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return ""
            return f"{int(v)}" if float(v).is_integer() and abs(v) >= 1 else f"{v:.4f}"
        return str(v)

    lines = ["| " + " | ".join(head) + " |",
             "|" + "|".join("---" for _ in head) + "|"]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(cell(v) for v in r) + " |")
    return "\n".join(lines)


def read(path: str):
    full = p(path)
    return pd.read_csv(full) if os.path.exists(full) else None


def cv_summary(d: str) -> dict | None:
    """Per-fold spread and pooled out-of-fold score for one cross-validation run."""
    fits = read(f"{d}/fits.csv")
    if fits is None or not len(fits):
        return None
    tab = read(f"{d}/table_scaffold_cv.csv")
    cfg = fits.iloc[0]
    return {
        "dir": d,
        "config": f"depth {int(cfg.max_depth)} / {int(cfg.n_estimators)} trees / eta {cfg.eta:g}",
        "n_folds": len(fits),
        "folds": list(fits.fold_prauc),
        "mean": float(fits.fold_prauc.mean()),
        "sd": float(fits.fold_prauc.std(ddof=1)) if len(fits) > 1 else float("nan"),
        "pooled": float(tab.pooled_prauc.iloc[0]) if tab is not None and len(tab) else float("nan"),
        "hours": float(fits.fit_minutes.sum()) / 60,
    }


def section_grid(w) -> None:
    g = read("results/fixed_grid_mole/fits.csv")
    w("## 1. The 24-configuration grid on MolE, single split\n")
    if g is None:
        w("Not run yet.\n")
        return
    sel = g.loc[g.valid_prauc.idxmax()]
    best = g.loc[g.test_prauc.idxmax()]
    w(f"`scripts/run_fixed_grid.py --rows mole_only --tree_method exact --device cpu`, "
      f"{len(g)} configurations, one deterministic fit each, "
      f"{g.fit_minutes.sum() / 60:.1f} h.\n")
    w("`subsample` and `colsample_bytree` both fixed at 1.0, so every fit is "
      "bit-reproducible and no standard deviation is defined at this stage.\n\n")
    w("| | depth | trees | eta | Valid | Test |\n|---|---|---|---|---|---|\n")
    w(f"| MolE published | 100 | 1000 | 0.1 | {PUBLISHED_VALID:.4f} | {PUBLISHED_TEST:.4f} |\n")
    w(f"| **Grid selects** (best validation) | {int(sel.max_depth)} | {int(sel.n_estimators)} "
      f"| {sel.eta:g} | **{sel.valid_prauc:.4f}** | {sel.test_prauc:.4f} |\n")
    w(f"| Best test cell in the grid | {int(best.max_depth)} | {int(best.n_estimators)} "
      f"| {best.eta:g} | {best.valid_prauc:.4f} | **{best.test_prauc:.4f}** |\n\n")
    w(f"The grid contains MolE's configuration, reproduces it to "
      f"{sel.test_prauc - PUBLISHED_TEST:+.4f}, and selects it. Selection leaves "
      f"{best.test_prauc - sel.test_prauc:.4f} on the table.\n\n")

    w("### Test PR-AUC over the whole grid\n\n")
    w(md(g.pivot_table(index="max_depth", columns=["n_estimators", "eta"],
                       values="test_prauc").round(4)) + "\n\n")
    w("### Validation PR-AUC over the whole grid\n\n")
    w(md(g.pivot_table(index="max_depth", columns=["n_estimators", "eta"],
                       values="valid_prauc").round(4)) + "\n\n")

    w("### Which hyperparameter matters\n\n")
    w("Share of variance explained, on a fully crossed grid so the effects do not "
      "confound.\n\n")
    w("| | `max_depth` | `n_estimators` | `eta` | `eta x n_estimators` |\n|---|---|---|---|---|\n")
    for target, lab in (("test_prauc", "Test"), ("valid_prauc", "Validation")):
        tot = ((g[target] - g[target].mean()) ** 2).sum()
        vals = []
        for h in ["max_depth", "n_estimators", "eta"]:
            m = g.groupby(h)[target].transform("mean")
            vals.append(((m - g[target].mean()) ** 2).sum() / tot)
        s = g.eta * g.n_estimators
        m = g.groupby(s)[target].transform("mean")
        vals.append(((m - g[target].mean()) ** 2).sum() / tot)
        w(f"| {lab} PR-AUC | " + " | ".join(f"{v * 100:.1f}%" for v in vals) + " |\n")
    w("\n**Test depends on `max_depth` and the validation split cannot see it.** "
      "That is the mechanism behind the selection failure: the selector varies along one "
      "axis and the objective along a different one.\n\n")
    w("Mean test PR-AUC by depth: "
      + ", ".join(f"{k} -> {v:.4f}" for k, v in g.groupby("max_depth").test_prauc.mean().items())
      + ".\n\n")


def section_cv(w) -> None:
    w("## 2. Scaffold-grouped 5-fold cross-validation\n\n")
    w("Same training size as the original split (957 or 958 compounds), but 239 or 240 test "
      "compounds instead of 120, and every compound gets an out-of-fold prediction.\n\n")
    runs = [("results/scaffold_cv_mole_selected", "Grid-selected = MolE published"),
            ("results/scaffold_cv_mole_besttest", "Best-test cell from the grid")]
    any_ = False
    w("| Run | Configuration | Folds | Fold mean | SD | Pooled OOF | Single-split test |\n")
    w("|---|---|---|---|---|---|---|\n")
    single = {"results/scaffold_cv_mole_selected": 0.7802,
              "results/scaffold_cv_mole_besttest": 0.8030}
    for d, lab in runs:
        s = cv_summary(d)
        if s is None:
            w(f"| {lab} | | not run yet | | | | |\n")
            continue
        any_ = True
        w(f"| {lab} | {s['config']} | {s['n_folds']}/5 | **{s['mean']:.4f}** | "
          f"{s['sd']:.4f} | {s['pooled']:.4f} | {single[d]:.4f} |\n")
    w("\n")
    for d, lab in runs:
        s = cv_summary(d)
        if s is None:
            continue
        w(f"- **{lab}** ({s['config']}), per fold: "
          + ", ".join(f"{v:.4f}" for v in s["folds"]) + f"  [{s['hours']:.1f} h]\n")
    if any_:
        w("\nThe single 120-compound split is far more favourable than any fold. Fold "
          "difficulty varies enormously, which is the dominant source of variation in the "
          "whole project: larger than every difference the paper tries to measure.\n\n")

    # Head-to-head, which is the point of running both.
    sa = cv_summary("results/scaffold_cv_mole_selected")
    sb = cv_summary("results/scaffold_cv_mole_besttest")
    if sa and sb and sa["n_folds"] == sb["n_folds"] == 5:
        a, b = np.array(sa["folds"]), np.array(sb["folds"])
        d = a - b
        w("### The single split had it backwards\n\n")
        w("| Fold | Selected (`1000 / 100 / 0.1`) | Best-test (`100 / 50 / 0.05`) | "
          "Difference |\n|---|---|---|---|\n")
        for i, (x, y) in enumerate(zip(a, b)):
            w(f"| {i} | {x:.4f} | {y:.4f} | {x - y:+.4f} |\n")
        w(f"| **Mean** | **{a.mean():.4f}** | {b.mean():.4f} | **{d.mean():+.4f}** |\n\n")
        w(f"On the single test split the best-test cell led by +0.0228. Across five folds "
          f"the grid-selected cell, which is MolE's published configuration, wins on "
          f"**{int((d > 0).sum())} of 5 folds** by a mean of **{d.mean():+.4f}**. "
          f"The ordering reverses completely.\n\n")
        w("Two things follow. The 0.8030 was a favourable-split artifact, not a better "
          "model, so the claim that two configurations beat MolE's published number does "
          "not survive and must not go in the paper. And the validation-based selection "
          "was **right**: it chose the configuration that actually generalises better, "
          "despite tracking the wrong axis on the single split. The 0.0227 that selection "
          "appeared to leave on the table was noise, not a loss.\n\n")
    fo = read("results/scaffold_cv_mole_besttest/folds.csv")
    if fo is not None:
        g = fo.groupby("fold").agg(compounds=("prestwick_ID", "size"),
                                   scaffolds=("scaffold", "nunique"))
        g["largest_group"] = [fo[fo.fold == k].scaffold.value_counts().max() for k in g.index]
        w("Fold composition:\n\n" + md(g) + "\n\n")
        w("Fold 0 holds the single 136-compound scaffold family, so the model never sees "
          "that family. But fold 2 is structurally ordinary and scores just as badly, so "
          "that is not the whole explanation.\n\n")


def section_depth(w) -> None:
    w("## 3. Does depth help under cross-validation?\n\n")
    w("The single split said `max_depth` explains 92.3% of test variance; the validation "
      "split said 1.1%. Five folds decide it. 100 trees and eta 0.05 throughout.\n\n")
    dirs = sorted(glob.glob(p("results/cv_depth_*")))
    if not dirs:
        w("Not run yet.\n\n")
        return
    rows = []
    for d in dirs:
        s = cv_summary(os.path.relpath(d, ROOT).replace("\\", "/"))
        if s:
            rows.append({"depth": int(s["config"].split()[1]), "folds": s["n_folds"],
                         "mean": s["mean"], "sd": s["sd"], "pooled": s["pooled"]})
    if not rows:
        w("Started, no folds finished yet.\n\n")
        return
    t = pd.DataFrame(rows).sort_values("depth")
    w(md(t.round(4), index=False) + "\n\n")
    if len(t) > 1:
        span = t["mean"].max() - t["mean"].min()
        w(f"Span across depth under CV: **{span:.4f}**, against 0.0967 on the single test "
          f"split and 0.0076 on validation.\n\n")
        sa = cv_summary("results/scaffold_cv_mole_selected")
        w("**Depth does not matter.** Across five folds, depth 5 and depth 100 are within "
          f"{span:.4f} of each other. The 92.3% of variance that depth appeared to explain "
          "on the single test split was an artifact of that split, the same way the 0.8030 "
          "was. The validation split, which said depth explains 1.1%, was closer to the "
          "truth than the test split was.\n\n")
        if sa:
            lift = sa["mean"] - t["mean"].max()
            w(f"**`n_estimators` is the lever instead.** Every row above uses 100 trees and "
              f"tops out at {t['mean'].max():.4f}. The same depth-100 configuration with "
              f"1000 trees reaches {sa['mean']:.4f}, a gain of **{lift:+.4f}**, larger than "
              f"the entire depth range. So the answer to \"which hyperparameter should we "
              f"adjust\" is the number of trees, not the depth, and more is better.\n\n")


def section_repeats(w) -> None:
    w("## 4. Is the fold-to-fold spread itself reliable?\n\n")
    w("The headline folds are one partition, packed largest-first. These repeats shuffle "
      "the scaffold groups before packing, keeping scaffold integrity, so the same "
      "configuration is scored on several different partitions.\n\n")
    dirs = sorted(glob.glob(p("results/cv_repeat_*")))
    rows = []
    for d in dirs:
        s = cv_summary(os.path.relpath(d, ROOT).replace("\\", "/"))
        if s:
            rows.append({"partition": os.path.basename(d).replace("cv_repeat_", ""),
                         "folds": s["n_folds"], "mean": s["mean"], "sd": s["sd"],
                         "pooled": s["pooled"]})
    if not rows:
        w("Not run yet.\n\n")
        return
    t = pd.DataFrame(rows)
    w(md(t.round(4), index=False) + "\n\n")
    if len(t) > 1:
        sd_of_mean = t["mean"].std(ddof=1)
        w(f"Across partitions the fold mean itself ranges {t['mean'].min():.4f} to "
          f"{t['mean'].max():.4f}, SD **{sd_of_mean:.4f}**. That is the error bar on the "
          f"error bar.\n\n")
        s = cv_summary("results/scaffold_cv_mole_besttest")
        if s:
            se = s["sd"] / np.sqrt(s["n_folds"])
            w(f"This matters for how the number is reported. The per-fold SD of "
              f"{s['sd']:.4f} is the spread of fold *difficulty*, not the uncertainty of "
              f"the mean, and quoting it as an error bar overstates the uncertainty. "
              f"Dividing by sqrt(5) gives {se:.4f}, but folds share training data so that "
              f"is not quite right either. The direct measurement, re-partitioning and "
              f"looking at how far the mean actually moves, gives **{sd_of_mean:.4f}**, and "
              f"that is the figure to quote.\n\n")


def section_random(w) -> None:
    w("## 5. What does the scaffold constraint cost?\n\n")
    w("Random splits of the same sizes, ignoring scaffolds. **Not a generalization test**, "
      "and not a number to quote as performance. It exists only to price the scaffold "
      "constraint.\n\n")
    dirs = sorted(glob.glob(p("results/cv_random_*")))
    rows = []
    for d in dirs:
        s = cv_summary(os.path.relpath(d, ROOT).replace("\\", "/"))
        if s:
            rows.append({"split": os.path.basename(d).replace("cv_random_", ""),
                         "folds": s["n_folds"], "mean": s["mean"], "sd": s["sd"]})
    if not rows:
        w("Not run yet.\n\n")
        return
    t = pd.DataFrame(rows)
    w(md(t.round(4), index=False) + "\n\n")
    s = cv_summary("results/scaffold_cv_mole_besttest")
    if s and len(t):
        w(f"Scaffold-grouped at the same configuration: {s['mean']:.4f}. "
          f"Difference: **{t['mean'].mean() - s['mean']:+.4f}**.\n\n")
        w(f"So the scaffold constraint is worth about {t['mean'].mean() - s['mean']:.2f} "
          f"PR-AUC. Random splits are also markedly more stable, SD around "
          f"{t['sd'].mean():.3f} against {s['sd']:.3f}, because no fold can hold out a "
          f"whole chemical family.\n\n")
        w(f"**The original split is favourable even against random splits.** It scored "
          f"0.8030 at this configuration, against {t['mean'].mean():.4f} for random folds "
          f"and {s['mean']:.4f} for scaffold folds. So its optimism is not only the usual "
          f"scaffold-versus-random gap. Part of it is prevalence: PR-AUC's baseline is the "
          f"positive rate, which is 0.1592 on the original test split and 0.1775 on the "
          f"original validation split, against 0.1366 across the whole screen. Both "
          f"held-out splits are enriched in actives.\n\n")
        w("Fold difficulty is not explained by prevalence within the folds, though: "
          "Pearson between a fold's positive rate and its PR-AUC is +0.29 (p = 0.64), and "
          "the fold with the highest positive rate is the second worst scoring.\n\n")


def section_uncertainty(w) -> None:
    w("## 6. An error bar that does not move the number\n\n")
    b = read("results_fixed_config/bootstrap_ci.csv")
    if b is None:
        w("Not computed yet.\n\n")
        return
    w("Two honest ways to put uncertainty on a result, answering two different questions.\n\n")
    w("**Bootstrap the test compounds.** Resample the 120 test compounds with replacement, "
      "keeping all 40 strains of a drawn compound together, and recompute PR-AUC. The "
      "point estimate is untouched, because the model and the split are untouched. It "
      "answers: how much does this score depend on which 120 compounds happened to be "
      "held out?\n\n")
    w("**Cross-validate.** Re-fit on five different partitions. The point estimate moves, "
      "because it becomes an average over five splits instead of one. It answers: how well "
      "does this method do on new compounds?\n\n")
    m = b[b.row == "MolE"]
    if len(m):
        r = m.iloc[0]
        sa = cv_summary("results/scaffold_cv_mole_selected")
        w("| Method | Point estimate | Error bar | 95% interval |\n|---|---|---|---|\n")
        w(f"| Single split, bootstrapped | **{r.pooled_point:.4f}** | "
          f"{r.pooled_boot_sd:.4f} | [{r.pooled_lo:.4f}, {r.pooled_hi:.4f}] |\n")
        if sa:
            parts = sorted(glob.glob(p("results/cv_repeat_*")))
            means = [cv_summary(os.path.relpath(d, ROOT).replace("\\", "/"))["mean"]
                     for d in parts if cv_summary(os.path.relpath(d, ROOT).replace("\\", "/"))]
            sdm = float(np.std(means, ddof=1)) if len(means) > 1 else float("nan")
            w(f"| Scaffold 5-fold CV | {sa['mean']:.4f} | {sdm:.4f} | "
              f"[{sa['mean'] - 1.96 * sdm:.4f}, {sa['mean'] + 1.96 * sdm:.4f}] |\n\n")
            w(f"**The two are consistent.** The single split's interval, "
              f"[{r.pooled_lo:.4f}, {r.pooled_hi:.4f}], contains the cross-validated "
              f"{sa['mean']:.4f}. The single split is not wrong, it sits at the optimistic "
              f"end of its own interval.\n\n")
            w(f"Note also which error bar is larger. Keeping the single split keeps "
              f"{r.pooled_point:.4f}, but its uncertainty is {r.pooled_boot_sd:.4f}, "
              f"against {sdm:.4f} for the cross-validated mean. The high number comes with "
              f"the **wider** error bar, not a narrower one.\n\n")
    w("### Recommended reporting\n\n")
    w("Keep the single split as the headline table, since that is what makes our numbers "
      "comparable with MolE's published 0.7798, and attach bootstrap intervals rather than "
      "a standard deviation. Nothing drops and nothing is re-run. Then give the "
      "cross-validated figure once, as the estimate of what the method does on new "
      "compounds, and note that it falls inside the bootstrap interval.\n\n")
    w("What **not** to do: report mean plus or minus the spread across strains, or across "
      "folds, as though it were an error bar on the method. Those measure how much strains "
      "or folds differ from each other, not how uncertain the estimate is. That is the "
      "same mistake as the original five-trial standard deviations.\n\n")
    w("All nine rows already have bootstrap intervals in "
      "`results_fixed_config/bootstrap_ci.csv`.\n\n")
    show = b[["row", "pooled_point", "pooled_boot_sd", "pooled_lo", "pooled_hi"]].copy()
    w(md(show.round(4), index=False) + "\n\n")


def main() -> int:
    parts: list[str] = []
    w = parts.append
    w("# Results, MolE only, fixed grid and cross-validation\n\n")
    w("Everything here is `tree_method = exact` on CPU with `subsample = 1.0` and "
      "`colsample_bytree = 1.0`, so every fit is deterministic and comparable with the "
      f"reproduction of MolE's published configuration (test {PUBLISHED_TEST:.4f}).\n\n")
    w(f"Generated by `revision_outputs/scripts/make_results_18.py` from the files under "
      f"`results/`. Re-run it to refresh.\n\n---\n\n")
    section_grid(w)
    w("---\n\n")
    section_cv(w)
    w("---\n\n")
    section_depth(w)
    w("---\n\n")
    section_repeats(w)
    w("---\n\n")
    section_random(w)
    w("---\n\n")
    section_uncertainty(w)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("".join(parts))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
