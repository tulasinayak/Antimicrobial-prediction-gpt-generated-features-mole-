"""The summary table: method, validation PR-AUC, test PR-AUC, compound-bootstrap SD.

One row per representation, all under MolE's published protocol with `tree_method = exact`
on CPU and `subsample = colsample_bytree = 1.0`, so every fit is deterministic.

The point estimates come from each representation's own 24-configuration grid, at the
configuration that grid selected on validation PR-AUC. The error bar is a bootstrap over
the 120 test compounds, resampling compounds and keeping all 40 strains of a drawn
compound together. That leaves the point estimate untouched: it quantifies how much the
score depends on which compounds were held out, which is the question the paper's claim
turns on. It is deliberately not the spread across strains or across folds, both of which
are available, much narrower, and measure the wrong thing.

The cross-validated column, where present, is the same configuration re-fitted over five
scaffold-grouped folds. It is a different quantity, performance on new compounds rather
than on this split, and it is reported alongside rather than instead.

    python -I revision_outputs/scripts/make_summary_table.py
"""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "revision_outputs", "summary_table.md")
CSV = os.path.join(ROOT, "revision_outputs", "summary_table.csv")
B = 4000

LABEL = {"mole_only": "MolE", "rdkit_only": "RDKit descriptors",
         "mole_plus_rdkit": "MolE + RDKit"}
CV_DIR = {"mole_only": "results/scaffold_cv_mole_selected"}
PUBLISHED = {"mole_only": (0.7009655554019908, 0.7797609717204966)}


def prauc(y: np.ndarray, p: np.ndarray) -> float:
    pr, rc, _ = precision_recall_curve(y, p)
    return float(auc(rc, pr))


def bootstrap_sd(preds: pd.DataFrame, seed: int = 0) -> tuple[float, float, float]:
    """Resample compounds with replacement; all strains of a compound move together."""
    y, p = preds.y_true.to_numpy(), preds.proba.to_numpy()
    comp = preds.prestwick_ID.to_numpy()
    uc = np.unique(comp)
    idx = {c: np.where(comp == c)[0] for c in uc}
    rng = np.random.default_rng(seed)
    vals = np.empty(B)
    for i in range(B):
        b = np.concatenate([idx[c] for c in rng.choice(uc, len(uc), replace=True)])
        vals[i] = prauc(y[b], p[b])
    return float(vals.std(ddof=1)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def grid_rows() -> list[dict]:
    out = []
    for d in sorted(glob.glob(os.path.join(ROOT, "results", "fixed_grid_*"))):
        tpath = os.path.join(d, "table_fixed_grid.csv")
        fpath = os.path.join(d, "fits.csv")
        if not (os.path.exists(tpath) and os.path.exists(fpath)):
            continue
        tab, fits = pd.read_csv(tpath), pd.read_csv(fpath)
        for _, sel in tab.iterrows():
            row = sel.row
            cfg_i = fits.loc[fits.valid_prauc.idxmax(), "config"] if (fits.row == row).all() \
                else fits[fits.row == row].loc[fits[fits.row == row].valid_prauc.idxmax(), "config"]
            rec = {"row": row, "label": LABEL.get(row, row.replace("mole_plus_", "MolE + ")),
                   "n_configs": int(sel.n_configs),
                   "config": f"{int(sel.best_trees)} / {int(sel.best_depth)} / {sel.best_eta:g}",
                   "valid": float(sel.valid), "test": float(sel.test),
                   "test_by_strain": float(sel.test_by_strain)}
            pred = os.path.join(d, "test_predictions", f"{row}_cfg{int(cfg_i):02d}.csv")
            if os.path.exists(pred):
                sd, lo, hi = bootstrap_sd(pd.read_csv(pred))
                rec.update(boot_sd=sd, boot_lo=lo, boot_hi=hi)
            out.append(rec)
    return out


def attach_cv(rec: dict) -> None:
    d = CV_DIR.get(rec["row"], f"results/scaffold_cv_{rec['row']}")
    f = os.path.join(ROOT, d, "fits.csv")
    if not os.path.exists(f):
        return
    fits = pd.read_csv(f)
    rec["cv_mean"] = float(fits.fold_prauc.mean())
    rec["cv_folds"] = len(fits)


def main() -> int:
    recs = grid_rows()
    if not recs:
        print("no grid results yet")
        return 0
    for r in recs:
        attach_cv(r)

    # MolE's bootstrap can come from the existing exact reproduction, same configuration.
    for r in recs:
        if r["row"] == "mole_only" and "boot_sd" not in r:
            pred = os.path.join(ROOT, "results/mole_original_protocol",
                                "test_predictions_exact_xgb3.2.0.csv")
            if os.path.exists(pred):
                sd, lo, hi = bootstrap_sd(pd.read_csv(pred))
                r.update(boot_sd=sd, boot_lo=lo, boot_hi=hi)

    df = pd.DataFrame(recs).sort_values("test", ascending=False)
    df.to_csv(CSV, index=False)

    lines = ["# Summary table\n",
             "One row per representation. Configuration is `n_estimators / max_depth / eta`, "
             "chosen by that row's own 24-configuration grid on validation PR-AUC, with "
             "`subsample` and `colsample_bytree` fixed at 1.0. `tree_method = exact` on CPU "
             "throughout.\n",
             "The error bar is a bootstrap over the 120 test compounds, 4000 draws, "
             "resampling compounds so all 40 strains of a drawn compound move together. "
             "It leaves the point estimate untouched. It is **not** the spread across "
             "strains or across folds: those are narrower and measure how much strains or "
             "folds differ from each other, not how uncertain the estimate is.\n",
             "| Method | Config | Val. PR-AUC | Test PR-AUC | Test bootstrap SD | "
             "Test 95% interval | Scaffold CV |",
             "|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        sd = f"{r.boot_sd:.4f}" if pd.notna(r.get("boot_sd")) else "-"
        ci = (f"[{r.boot_lo:.4f}, {r.boot_hi:.4f}]"
              if pd.notna(r.get("boot_lo")) else "-")
        cv = (f"{r.cv_mean:.4f}" + ("" if r.get("cv_folds") == 5 else f" ({int(r.cv_folds)}/5)")
              if pd.notna(r.get("cv_mean")) else "pending")
        lines.append(f"| {r.label} | {r.config} | {r.valid:.4f} | {r.test:.4f} | {sd} | "
                     f"{ci} | {cv} |")
    if "mole_only" in set(df.row):
        v, t = PUBLISHED["mole_only"]
        lines.append(f"\nMolE published, for reference: validation {v:.4f}, test {t:.4f}.\n")
    lines.append("\n`Scaffold CV` is the same configuration re-fitted over five "
                 "scaffold-grouped folds: a different quantity, performance on new "
                 "compounds rather than on this split, reported alongside rather than "
                 "instead. It is expected to be lower, because the single split is "
                 "favourable.\n")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {OUT}")
    print("\n".join(lines[4:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
