"""Train every Table 1 row with MolE's published configuration held FIXED (no search).

MolE's selected configuration (n_estimators=1000, max_depth=100, eta=0.1, subsample=1.0)
applied to every representation, with the rest of their protocol: raw features with
NaN -> 0, no standardisation, no early stopping, no column subsampling, no class
weighting, one-hot strain encoding, and the published 957/120/120 scaffold split.

This is NOT a hyperparameter search. The configuration is deterministic under both
tree methods (subsample = 1.0 and colsample_bytree = 1.0), so repeated fits with
different seeds are expected to be bit-identical; --seeds lets that be checked rather
than assumed, and the aggregation reports how many fits of a row actually differ
instead of a standard deviation that would be zero by construction.

Both metrics are reported: pooled PR-AUC = auc(recall, precision) over all
compound x strain pairs (the MolE paper's metric) and the mean per-strain average
precision over the 40 strains (the metric of our Table 1).

Every fit is appended to <out>/per_fit.csv, so an interrupted run resumes.

Usage:
    python -I scripts/run_fixed_config.py --only rdkit_only --seeds 0,1,2,3,4
    python -I scripts/run_fixed_config.py --seeds 0
    python -I scripts/run_fixed_config.py --aggregate_only
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reproduce_mole_original import (MOLE_BEST, SF3, SPLIT_TSV, get_split,  # noqa: E402
                                     load_block, load_labels)

ROWS = [
    ("MolE", "mole"),
    ("RDKit descriptors", "chemdesc"),
    ("MolE + RDKit", "mole,chemdesc"),
    ("MolE + GPT-4o-mini", "mole,gpt:gpt-4o-mini"),
    ("MolE + GPT-4.1-mini", "mole,gpt:gpt-4.1-mini"),
    ("MolE + GPT-4o", "mole,gpt:gpt-4o"),
    ("MolE + GPT-4.1", "mole,gpt:gpt-4.1"),
    ("MolE + GPT-5.1", "mole,gpt:gpt-5.1"),
    ("MolE + GPT-5.2", "mole,gpt:gpt-5.2"),
]
GPT_ONLY = [(f"GPT-{m} only", f"gpt:gpt-{m}")
            for m in ["4o-mini", "4.1-mini", "4o", "4.1", "5.1", "5.2"]]
SLUG = {name: name.replace(" + ", "_plus_").replace(" ", "_").lower() for name, _ in ROWS + GPT_ONLY}

# Our Table 1 (restricted search, five trials), mean per-strain test PR-AUC, for the
# "difference from Table 1" column. Read from results/table1_trials/table1.csv.
TABLE1_CSV = "results/table1_trials/table1.csv"
TABLE1_NAMES = {"MolE": "MolE embeddings only", "RDKit descriptors": "Chemical descriptors only",
                "MolE + RDKit": "MolE + chemical descriptors"}


def per_strain_ap(y: np.ndarray, p: np.ndarray, strains: pd.Series) -> float:
    """Mean average precision over strains, equal weight, skipping single-class strains.

    y, p and strains are aligned positionally: get_split returns the features, labels
    and metadata of one split in a single row order.
    """
    s = np.asarray(strains)
    scores = []
    for name in np.unique(s):
        mask = s == name
        if 0 < y[mask].sum() < mask.sum():
            scores.append(average_precision_score(y[mask], p[mask]))
    return float(np.mean(scores))


def pooled_prauc(y: np.ndarray, p: np.ndarray) -> float:
    precision, recall, _ = precision_recall_curve(y, p)
    return float(auc(recall, precision))


def fit_row(data, seed: int, tree_method: str, device: str, nthread: int) -> dict:
    X_tr, y_tr, _ = data["train"]
    model = XGBClassifier(**MOLE_BEST, tree_method=tree_method, base_score=0.5,
                          device=device, random_state=seed, n_jobs=nthread)
    started = time.time()
    model.fit(X_tr, y_tr)
    minutes = (time.time() - started) / 60

    out = {"n_features": int(X_tr.shape[1]), "fit_minutes": round(minutes, 2)}
    for part in ("valid", "test"):
        X, y, meta = data[part]
        p = model.predict_proba(X)[:, 1]
        out[f"{part}_pooled"] = pooled_prauc(y, p)
        out[f"{part}_per_strain"] = per_strain_ap(y, p, meta["taxa_name"])
        if part == "test":
            out["_test_pred"] = pd.DataFrame({"prestwick_ID": meta["prestwick_ID"].to_numpy(),
                                              "taxa_name": meta["taxa_name"].to_numpy(),
                                              "y_true": y, "proba": p})
    return out


def run(args) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    fits_path = os.path.join(args.output_dir, "per_fit.csv")
    done = pd.read_csv(fits_path) if os.path.exists(fits_path) else pd.DataFrame()
    have = set(zip(done["row"], done["seed"])) if len(done) else set()

    labels = load_labels(SF3)
    split = pd.read_csv(SPLIT_TSV, sep="\t", index_col="prestwick_ID")["split"]
    wanted = ROWS + (GPT_ONLY if args.include_gpt_only else [])
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        wanted = [(n, b) for n, b in wanted if n in keep or SLUG[n] in keep]
    seeds = [int(s) for s in args.seeds.split(",")]

    for name, blocks in wanted:
        if all((name, s) in have for s in seeds):
            print(f"{name}: all requested seeds present, skipping", flush=True)
            continue
        features = pd.concat([load_block(b) for b in blocks.split(",")], axis=1, join="outer")
        data = get_split(features, labels, split)
        for seed in seeds:
            if (name, seed) in have:
                continue
            res = fit_row(data, seed, args.tree_method, args.device, args.nthread)
            preds = res.pop("_test_pred")
            preds.to_csv(os.path.join(
                args.output_dir, f"test_predictions_{SLUG[name]}_seed{seed}.csv"), index=False)
            rec = {"row": name, "blocks": blocks, "fit": seeds.index(seed), "seed": seed,
                   "tree_method": args.tree_method, "device": args.device,
                   "n_estimators": MOLE_BEST["n_estimators"], "max_depth": MOLE_BEST["max_depth"],
                   "eta": MOLE_BEST["eta"], "subsample": MOLE_BEST["subsample"], **res}
            pd.DataFrame([rec]).to_csv(fits_path, mode="a", index=False,
                                       header=not os.path.exists(fits_path))
            have.add((name, seed))
            print(f"{name} seed {seed}: test pooled {res['test_pooled']:.4f} "
                  f"per-strain {res['test_per_strain']:.4f} ({res['fit_minutes']:.1f} min)",
                  flush=True)


def aggregate(args) -> None:
    fits = pd.read_csv(os.path.join(args.output_dir, "per_fit.csv"))
    tree = ", ".join(sorted(fits.tree_method.unique())) + " trees on " \
        + ", ".join(sorted(fits.device.unique())).upper()

    t1 = {}
    if os.path.exists(TABLE1_CSV):
        d = pd.read_csv(TABLE1_CSV).set_index("row")
        for name, _ in ROWS:
            key = TABLE1_NAMES.get(name, name)
            if key in d.index:
                t1[name] = float(d.loc[key, "test_pr_auc_mean"])

    order = [n for n, _ in ROWS + GPT_ONLY if n in set(fits.row)]
    rows = []
    for name in order:
        g = fits[fits.row == name]
        identical = int(g.test_pooled.round(10).nunique() == 1)
        rows.append({
            "row": name, "n_fits": len(g), "n_features": int(g.n_features.iloc[0]),
            "test_pooled": g.test_pooled.mean(), "test_per_strain": g.test_per_strain.mean(),
            "val_pooled": g.valid_pooled.mean(), "val_per_strain": g.valid_per_strain.mean(),
            "distinct_test_values": int(g.test_pooled.round(10).nunique()),
            "all_fits_identical": bool(identical),
            "table1_per_strain": t1.get(name, np.nan),
            "fit_minutes": g.fit_minutes.sum(),
        })
    table = pd.DataFrame(rows)
    table["diff_vs_table1"] = table.test_per_strain - table.table1_per_strain
    base = table.loc[table.row == "MolE", "test_pooled"]
    table["diff_vs_mole_pooled"] = table.test_pooled - (base.iloc[0] if len(base) else np.nan)
    table.to_csv(os.path.join(args.output_dir, "table_fixed_config.csv"), index=False)

    def md(df: pd.DataFrame, cols: list[tuple[str, str]]) -> str:
        head = "| " + " | ".join(h for h, _ in cols) + " |\n|" + "---|" * len(cols) + "\n"
        body = ""
        for _, r in df.iterrows():
            cells = []
            for _, k in cols:
                v = r[k]
                cells.append("--" if pd.isna(v) else
                             (f"{v:+.4f}" if k.startswith("diff") else
                              (f"{v:.4f}" if isinstance(v, float) else str(v))))
            body += "| " + " | ".join(cells) + " |\n"
        return head + body

    main = table[table.row.isin([n for n, _ in ROWS])]
    extra = table[table.row.isin([n for n, _ in GPT_ONLY])]
    total_min = fits.fit_minutes.sum()
    nfits = len(fits)
    ident = table.all_fits_identical.all()

    lines = [
        "# Table 1 under MolE's published configuration, held fixed",
        "",
        f"`scripts/run_fixed_config.py --tree_method {fits.tree_method.iloc[0]}`. "
        f"No hyperparameter search: every row uses MolE's selected configuration "
        f"(n_estimators = {MOLE_BEST['n_estimators']}, max_depth = {MOLE_BEST['max_depth']}, "
        f"eta = {MOLE_BEST['eta']}, subsample = {MOLE_BEST['subsample']}), with raw features "
        "(NaN to 0), no standardisation, no early stopping, no column subsampling and no class "
        "weighting, on the published 957/120/120 scaffold split. Tree method: "
        f"**{tree}**.",
        "",
        "## Main table",
        "",
        md(main, [("Representation", "row"), ("Features", "n_features"),
                  ("Val pooled", "val_pooled"), ("Test pooled", "test_pooled"),
                  ("Test per-strain", "test_per_strain"),
                  ("vs MolE (pooled)", "diff_vs_mole_pooled"),
                  ("Table 1 per-strain", "table1_per_strain"),
                  ("diff vs Table 1", "diff_vs_table1")]),
    ]
    if len(extra):
        lines += ["## GPT features alone", "",
                  md(extra, [("Representation", "row"), ("Features", "n_features"),
                             ("Test pooled", "test_pooled"),
                             ("Test per-strain", "test_per_strain"),
                             ("vs MolE (pooled)", "diff_vs_mole_pooled")])]
    lines += [
        "## Determinism",
        "",
        f"{'Every' if ident else 'Not every'} row's repeated fits are identical to 10 decimal "
        "places. The configuration fixes `subsample = 1.0` and leaves `colsample_bytree = 1.0`, "
        "so nothing in the fit is stochastic and the random seed has no effect. No standard "
        "deviation is reported, because it would be exactly zero by construction rather than an "
        "estimate of anything.",
        "",
        md(table[["row", "n_fits", "distinct_test_values", "all_fits_identical"]],
           [("Representation", "row"), ("Fits", "n_fits"),
            ("Distinct test values", "distinct_test_values"), ("Identical", "all_fits_identical")]),
        "## Compute",
        "",
        f"{nfits} fits, {total_min / 60:.1f} CPU-hours of fitting "
        f"({total_min:.0f} minutes), xgboost {__import__('xgboost').__version__}.",
        "",
    ]
    out = os.path.join(args.output_dir, "results.md")
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwrote {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree_method", default="exact", choices=["exact", "hist"],
                    help="exact reproduces MolE's published 0.7802; hist gives 0.7655.")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                    help="cuda supports hist only, so it cannot reproduce the published number.")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--only", default=None, help="Comma-separated subset of row names or slugs.")
    ap.add_argument("--include_gpt_only", action="store_true")
    ap.add_argument("--nthread", type=int, default=os.cpu_count())
    ap.add_argument("--output_dir", default="results_fixed_config")
    ap.add_argument("--aggregate_only", action="store_true")
    args = ap.parse_args()
    if args.device == "cuda" and args.tree_method == "exact":
        ap.error("exact is CPU-only in XGBoost; use --tree_method hist with --device cuda.")
    if not args.aggregate_only:
        run(args)
    aggregate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
