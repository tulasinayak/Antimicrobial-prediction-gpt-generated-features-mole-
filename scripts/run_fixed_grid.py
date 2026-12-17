"""Exhaustive search over a small fixed grid, one deterministic fit per configuration.

Why this exists
---------------
MolE's own protocol draws 5 configurations at random from a 320-point space and fits each
5 times. Repeating that 5 times gave 0.7146 +/- 0.0211 on MolE, where the spread is the
variability of *which configuration the search picks*, not of a model: across 9 rows, 8
selected 5 distinct configurations in 5 trials. That is not an error bar anyone can read.

This script replaces the sampling with a fixed, fully crossed grid proposed by Sebastian:

    max_depth {5, 10, 50, 100} x n_estimators {100, 300, 1000} x eta {0.05, 0.1}

24 configurations, containing MolE's published winner at 1000 / 100 / 0.1.

`subsample` is fixed at 1.0 and `colsample_bytree` is left at its default 1.0, which is
what MolE's winner uses and what MolE never searched. With both at 1.0 XGBoost consults no
random number generator, so every fit is deterministic and bit-reproducible. That is why
one fit per configuration suffices here where the old protocol needed five, and it is also
why no standard deviation is defined at this stage: repeating a fit returns the identical
number. Error bars come separately, from re-evaluating the selected configuration on
different scaffold splits (scripts/run_scaffold_cv.py).

Because the grid is fully crossed, the effect of each hyperparameter separates cleanly,
which an unbalanced set of random draws cannot do. --aggregate_only reports that
decomposition alongside the selection.

Every fit is appended to <out>/fits.csv, so an interrupted run resumes where it stopped.
This writes to a new directory and touches no existing result.

Usage
-----
    python -I scripts/run_fixed_grid.py --rows mole_only --tree_method exact --device cpu \
        --output_dir results/fixed_grid_mole
    python -I scripts/run_fixed_grid.py --rows mole_only --smoke          # minutes, not hours
    python -I scripts/run_fixed_grid.py --aggregate_only --output_dir results/fixed_grid_mole
    # step 3, if the winner lands on an edge of the grid:
    python -I scripts/run_fixed_grid.py --rows mole_only --extra_n_estimators 2000 ...
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reproduce_mole_original import (SF3, SPLIT_TSV, device_kwargs, get_split,  # noqa: E402
                                     load_block, load_labels, metrics)
from run_mole_protocol_search import ROWS  # noqa: E402

GRID = {"max_depth": [5, 10, 50, 100],
        "n_estimators": [100, 300, 1000],
        "eta": [0.05, 0.1]}
SUBSAMPLE = 1.0          # fixed, not searched: MolE's winner, and makes the fit deterministic
HP = ["max_depth", "n_estimators", "eta"]

# MolE's published winner, which must appear in the grid for the comparison to mean
# anything. Guarded rather than trusted, since the grid is meant to be edited.
MOLE_BEST = {"max_depth": 100, "n_estimators": 1000, "eta": 0.1}
PUBLISHED_TEST = 0.7797609717204966


def grid_configs(extra_n_estimators: list[int] | None = None,
                 extra_eta: list[float] | None = None) -> list[dict]:
    """The full crossing, in a fixed order so configuration ids are stable across runs."""
    space = {k: list(v) for k, v in GRID.items()}
    space["n_estimators"] = space["n_estimators"] + list(extra_n_estimators or [])
    space["eta"] = space["eta"] + list(extra_eta or [])
    keys = ["max_depth", "n_estimators", "eta"]
    return [dict(zip(keys, vals)) for vals in itertools.product(*(space[k] for k in keys))]


def per_strain_macro(keys: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> float:
    """Mean PR-AUC over strains, the metric the submitted Table 1 used.

    Strains whose test fold holds no positive are undefined and are skipped, as MolE's own
    per-strain reporting does.
    """
    df = keys.assign(y=y, p=p)
    vals = []
    for _, g in df.groupby("taxa_name"):
        if g.y.nunique() < 2:
            continue
        vals.append(metrics(g.y.to_numpy(), g.p.to_numpy())["prauc_trapz"])
    return float(np.mean(vals)) if vals else float("nan")


def fit_one(data, cfg: dict, device: str, nthread: int, tree_method: str,
            pred_path: str | None = None) -> dict:
    X_tr, y_tr, _ = data["train"]
    model = XGBClassifier(n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
                          learning_rate=cfg["eta"], subsample=SUBSAMPLE,
                          objective="binary:logistic", tree_method=tree_method,
                          **device_kwargs(device),
                          base_score=0.5, random_state=1234, n_jobs=nthread)
    model.fit(X_tr, y_tr)
    out = {}
    for name in ("valid", "test"):
        X, y, keys = data[name]
        p = model.predict_proba(X)[:, 1]
        m = metrics(y, p)
        out[f"{name}_prauc"] = m["prauc_trapz"]
        out[f"{name}_ap"] = m["average_precision"]
        out[f"{name}_macro_by_strain"] = per_strain_macro(keys, y, p)
        # Per-pair test probabilities are what a compound bootstrap needs. Without them the
        # selected configuration would have to be refitted just to get an interval.
        if name == "test" and pred_path:
            keys.assign(y_true=y, proba=p).to_csv(pred_path, index=False)
    return out


def run(args) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    fits_path = os.path.join(args.output_dir, "fits.csv")
    done = pd.read_csv(fits_path) if os.path.exists(fits_path) else pd.DataFrame()
    have = set(map(tuple, done[["row", "config"]].values)) if len(done) else set()
    existing_cols = list(done.columns) if len(done) else None

    configs = grid_configs(args.extra_n_estimators, args.extra_eta)
    if not args.smoke and not any(all(c[k] == v for k, v in MOLE_BEST.items()) for c in configs):
        raise SystemExit(f"the grid does not contain MolE's published configuration "
                         f"{MOLE_BEST}; fix GRID before running")
    only = {int(c) for c in args.configs.split(",")} if args.configs else None

    labels = load_labels(SF3)
    split = pd.read_csv(SPLIT_TSV, sep="\t", index_col="prestwick_ID")["split"]

    for row in args.rows.split(","):
        blocks = ROWS[row].split(",")
        features = pd.concat([load_block(b) for b in blocks], axis=1, join="outer")
        data = get_split(features, labels, split)
        print(f"{row}: train {data['train'][0].shape}, {len(configs)} configurations, "
              f"tree_method={args.tree_method}", flush=True)
        for i, cfg in enumerate(configs):
            if only is not None and i not in only:
                continue
            if (row, i) in have:
                continue
            use = dict(cfg)
            if args.smoke:
                use = {**use, "n_estimators": 10, "max_depth": min(use["max_depth"], 5)}
            preds_dir = os.path.join(args.output_dir, "test_predictions")
            os.makedirs(preds_dir, exist_ok=True)
            started = time.time()
            res = fit_one(data, use, args.device, args.nthread, args.tree_method,
                          pred_path=os.path.join(preds_dir, f"{row}_cfg{i:02d}.csv"))
            minutes = (time.time() - started) / 60
            rec = {"row": row, "config": i, **cfg, "subsample": SUBSAMPLE,
                   "tree_method": args.tree_method, **res, "fit_minutes": round(minutes, 2)}
            frame = pd.DataFrame([rec])
            if existing_cols is not None:
                frame = frame.reindex(columns=existing_cols)
            frame.to_csv(fits_path, mode="a", index=False, header=not os.path.exists(fits_path))
            if existing_cols is None:
                existing_cols = list(frame.columns)
            have.add((row, i))
            print(f"  [{i + 1}/{len(configs)}] depth {cfg['max_depth']:3d} "
                  f"trees {cfg['n_estimators']:4d} eta {cfg['eta']:.2f}: "
                  f"val {res['valid_prauc']:.4f} test {res['test_prauc']:.4f} "
                  f"({minutes:.1f} min)", flush=True)


def importance(g: pd.DataFrame, target: str) -> dict:
    """One-way share of variance per hyperparameter.

    The grid is fully crossed and has one fit per cell, so these shares are not confounded
    by an unequal design the way the random-draw fits are. They still omit interactions,
    which is why eta x n_estimators is reported separately as a single axis.
    """
    tot = ((g[target] - g[target].mean()) ** 2).sum()
    if tot == 0:
        return {h: float("nan") for h in HP}
    out = {}
    for h in HP:
        m = g.groupby(h)[target].transform("mean")
        out[h] = ((m - g[target].mean()) ** 2).sum() / tot
    s = g.eta * g.n_estimators
    m = g.groupby(s)[target].transform("mean")
    out["eta x n_estimators"] = ((m - g[target].mean()) ** 2).sum() / tot
    return out


def aggregate(args) -> None:
    fits = pd.read_csv(os.path.join(args.output_dir, "fits.csv"))
    n_expected = len(grid_configs(args.extra_n_estimators, args.extra_eta))
    pd.set_option("display.width", 200)

    rows = []
    for row, g in fits.groupby("row", sort=False):
        if len(g) < n_expected:
            print(f"{row}: {len(g)}/{n_expected} configurations done, "
                  f"missing {sorted(set(range(n_expected)) - set(g.config))}", flush=True)
        best = g.loc[g.valid_prauc.idxmax()]
        on_edge = [h for h in HP
                   if best[h] in (max(g[h]),) and len(g[h].unique()) > 1 and h != "max_depth"]
        rows.append({"row": row, "n_configs": len(g),
                     "best_depth": int(best.max_depth), "best_trees": int(best.n_estimators),
                     "best_eta": float(best.eta),
                     "valid": best.valid_prauc, "test": best.test_prauc,
                     "test_by_strain": best.test_macro_by_strain,
                     "best_test_in_grid": g.test_prauc.max(),
                     "edge": ",".join(on_edge) or "-"})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(args.output_dir, "table_fixed_grid.csv"), index=False)
    print("\nSelected configuration per row (best validation PR-AUC):")
    print(table.round(4).to_string(index=False))

    for row, g in fits.groupby("row", sort=False):
        if len(g) < 4:
            continue
        print(f"\n=== {row}: share of variance explained, {len(g)} configurations")
        for target in ("valid_prauc", "test_prauc"):
            imp = importance(g, target)
            print(f"  {target:12s} " + "  ".join(
                f"{k} {v * 100:5.1f}%" for k, v in sorted(imp.items(), key=lambda kv: -kv[1])))
        print("  mean test by level:")
        for h in HP:
            lv = g.groupby(h).test_prauc.mean()
            print(f"    {h:14s} span {lv.max() - lv.min():.4f}   "
                  + "  ".join(f"{k}:{v:.4f}" for k, v in lv.items()))
        shrink = g.groupby(g.eta * g.n_estimators).test_prauc.mean()
        print("    eta x trees    " + "  ".join(f"{k:g}:{v:.4f}" for k, v in shrink.items()))

        if row == "mole_only":
            m = g[(g.max_depth == MOLE_BEST["max_depth"])
                  & (g.n_estimators == MOLE_BEST["n_estimators"])
                  & (g.eta == MOLE_BEST["eta"])]
            if len(m):
                t = float(m.test_prauc.iloc[0])
                print(f"\n  MolE's published cell (1000/100/0.1): test {t:.4f}, "
                      f"published {PUBLISHED_TEST:.4f}, diff {t - PUBLISHED_TEST:+.4f}")
                sel = table.loc[table.row == "mole_only"].iloc[0]
                picked = (sel.best_depth == MOLE_BEST["max_depth"]
                          and sel.best_trees == MOLE_BEST["n_estimators"]
                          and sel.best_eta == MOLE_BEST["eta"])
                print(f"  grid selects it: {'yes' if picked else 'NO -> ' + str(dict(sel[['best_depth', 'best_trees', 'best_eta']]))}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", default="mole_only", help=f"Comma-separated, from: {', '.join(ROWS)}")
    ap.add_argument("--tree_method", default="exact", choices=["exact", "hist"],
                    help="exact matches MolE's xgboost 1.6.2 default at this data size; "
                         "CUDA has no exact implementation.")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--nthread", type=int, default=os.cpu_count())
    ap.add_argument("--configs", default="",
                    help="Comma-separated configuration indices, to split a run across "
                         "sessions with a wall-clock limit. Default: all.")
    ap.add_argument("--extra_n_estimators", type=int, nargs="*", default=None,
                    help="Step 3 refinement: extra n_estimators values appended to the grid.")
    ap.add_argument("--extra_eta", type=float, nargs="*", default=None,
                    help="Step 3 refinement: extra eta values appended to the grid.")
    ap.add_argument("--smoke", action="store_true",
                    help="10 trees, depth <= 5: checks the plumbing in minutes.")
    ap.add_argument("--aggregate_only", action="store_true")
    ap.add_argument("--output_dir", default="results/fixed_grid")
    args = ap.parse_args()

    if args.tree_method == "exact" and args.device == "cuda":
        ap.error("--tree_method exact is CPU-only; use --device cpu")
    if not args.aggregate_only:
        run(args)
    aggregate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
