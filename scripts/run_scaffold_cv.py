"""Scaffold-grouped k-fold cross-validation over the whole Maier screen.

Why this exists
---------------
Every result in the paper is evaluated on one 120-compound test split. A paired
comparison on that split has a standard error of about 0.0134 pooled PR-AUC, so the
smallest difference detectable at 80% power is roughly 0.038 -- larger than every
difference between the GPT rows. This script widens the test set: each of the 1197
compounds gets an out-of-fold prediction.

How much that actually buys, measured rather than assumed. At a cheap configuration
(30 trees, depth 5) on MolE vs RDKit, holding everything else equal:

    single 120-compound split   diff +0.0482   SE 0.0450
    5-fold scaffold CV          diff +0.0280   SE 0.0239   -> 1.88x tighter

Not the sqrt(1197/120) = 3.16x that i.i.d. scaling predicts, because out-of-fold
predictions come from five different models and the scaffold-grouped folds differ in
difficulty (fold PR-AUC spanned 0.44 to 0.74 in that test), which adds between-fold
variance. Carrying 1.88x over to the real configuration takes the paired SE from 0.0134
to about 0.0071 and the detectable difference from 0.038 to about 0.020. That is enough
to resolve GPT-4o-mini vs GPT-5.2 (0.0228) but still not GPT-4.1-mini vs GPT-5.2
(0.0104) or GPT-4o vs GPT-5.2 (0.0046). Those two gaps are out of reach of this dataset.

Note also that the single split put the MolE-RDKit difference at +0.0482 and the CV at
+0.0280. A small test set does not only add noise, it inflates the differences that
happen to come out on top.

It also removes selection noise, by holding one configuration fixed for every
representation instead of searching per trial. Those are two different questions:
"do GPT features help" and "which hyperparameters win". Mixing them injects the search's
0.021 trial-to-trial spread into every comparison.

Design
------
* Folds are grouped by Bemis-Murcko scaffold, so no scaffold appears in both train and
  test. 1197 compounds give 733 scaffolds, 82% of them singletons, largest group 136.
  Groups are packed largest-first into the currently smallest fold, which is
  deterministic and needs no seed. Five folds of ~240 compounds balance cleanly; ten do
  not, because the 136-compound group overflows a fold.
* Default configuration is MolE's published winner (n_estimators=1000, max_depth=100,
  eta=0.1, subsample=1.0). Because subsample=1.0 and colsample_bytree stays at its
  default 1.0, each fit is deterministic, so one fit per fold suffices.
* Preprocessing matches MolE's and `reproduce_mole_original.get_split` exactly: raw
  features, NaN set to 0, alphabetical strain one-hots, no scaling, no class weighting,
  no early stopping, no feature filtering.
* Out-of-fold probabilities are written per row, which is what makes the paired
  bootstrap over all 1197 compounds possible afterwards.

This writes to a new directory and touches no existing results.

Usage
-----
    python scripts/run_scaffold_cv.py --folds_only          # build and inspect folds
    python scripts/run_scaffold_cv.py --device cuda --tree_method hist
    python scripts/run_scaffold_cv.py --aggregate_only

On GPU the whole thing is 5 folds x 9 rows = 45 deterministic fits, about an hour.
On CPU with exact trees it is far slower; use --tree_method hist unless you need to be
comparable with `results_fixed_config`, which is exact.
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
from reproduce_mole_original import (MOLE_BEST, SF3, SPLIT_TSV, load_block,  # noqa: E402
                                     load_labels)

PRESTWICK = "data/raw_data/prestwick_library_screened.tsv.gz"

ROWS = {
    "mole": "mole",
    "rdkit": "chemdesc",
    "mole_plus_rdkit": "mole,chemdesc",
    "mole_plus_gpt-4o-mini": "mole,gpt:gpt-4o-mini",
    "mole_plus_gpt-4.1-mini": "mole,gpt:gpt-4.1-mini",
    "mole_plus_gpt-4o": "mole,gpt:gpt-4o",
    "mole_plus_gpt-4.1": "mole,gpt:gpt-4.1",
    "mole_plus_gpt-5.1": "mole,gpt:gpt-5.1",
    "mole_plus_gpt-5.2": "mole,gpt:gpt-5.2",
}
DEFAULT_ROWS = ",".join(ROWS)


# ---------------------------------------------------------------- folds

def murcko_scaffolds(ids: list[str]) -> pd.Series:
    """Bemis-Murcko scaffold SMILES per compound; unparseable ones get a unique label."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")

    lib = pd.read_csv(PRESTWICK, sep="\t")
    smiles = (lib[["prestwick_ID", "rdkit_canonical_smile"]]
              .drop_duplicates("prestwick_ID").set_index("prestwick_ID")
              ["rdkit_canonical_smile"])
    out = {}
    for cid in ids:
        smi = smiles.get(cid)
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            out[cid] = f"__unparsed__{cid}"   # its own group, never shared
            continue
        try:
            out[cid] = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or f"__acyclic__{cid}"
        except Exception:
            out[cid] = f"__unparsed__{cid}"
    return pd.Series(out, name="scaffold")


def make_folds(ids: list[str], k: int, fold_seed: int | None = None,
               random_folds: bool = False) -> pd.DataFrame:
    """Pack scaffold groups largest-first into the currently smallest fold.

    fold_seed shuffles the group order before packing instead of sorting largest-first.
    The default, None, keeps the deterministic packing and needs no seed; a seed exists so
    the same configuration can be re-evaluated on several *different* partitions, which
    separates genuine fold-to-fold variance from the luck of one particular assignment.
    Group integrity is preserved either way: a scaffold never spans folds.

    random_folds ignores scaffolds entirely and splits compounds at random, which is not a
    valid generalization test. It exists only as a contrast, to measure what the scaffold
    constraint costs. It requires a seed.
    """
    scaf = murcko_scaffolds(ids)
    if random_folds:
        if fold_seed is None:
            raise ValueError("--random_folds needs --fold_seed")
        shuffled = list(ids)
        np.random.default_rng(fold_seed).shuffle(shuffled)
        rows = [{"prestwick_ID": cid, "scaffold": scaf[cid], "fold": i % k}
                for i, cid in enumerate(shuffled)]
        return pd.DataFrame(rows).sort_values("prestwick_ID").reset_index(drop=True)

    groups = (scaf.reset_index().rename(columns={"index": "prestwick_ID"})
              .groupby("scaffold")["prestwick_ID"].apply(list))
    if fold_seed is None:
        # deterministic order: largest group first, scaffold string breaks ties
        order = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    else:
        order = sorted(groups.items(), key=lambda kv: kv[0])
        idx = np.random.default_rng(fold_seed).permutation(len(order))
        order = [order[i] for i in idx]
    folds: list[list[str]] = [[] for _ in range(k)]
    for _, members in order:
        target = min(range(k), key=lambda i: (len(folds[i]), i))
        folds[target].extend(members)
    rows = [{"prestwick_ID": cid, "scaffold": scaf[cid], "fold": i}
            for i, members in enumerate(folds) for cid in members]
    return pd.DataFrame(rows).sort_values("prestwick_ID").reset_index(drop=True)


# ---------------------------------------------------------------- data

def build_matrix(blocks: str, labels: pd.DataFrame) -> pd.DataFrame:
    """One long frame of compound-strain pairs, built exactly as MolE's get_split does."""
    features = pd.concat([load_block(b) for b in blocks.split(",")], axis=1, join="outer")
    strains = list(labels.columns)
    taxa_ohe = pd.DataFrame(
        (np.array(strains)[:, None] == np.array(sorted(strains))[None, :]).astype(float),
        index=strains, columns=[f"strain_{s}" for s in sorted(strains)])

    melt = labels.unstack().reset_index().rename(columns={0: "label", "level_0": "taxa_name"})
    features = features.copy()
    features.columns = [str(c) for c in features.columns]
    features = features.fillna(0)

    joined = melt.join(features, on="prestwick_ID").join(taxa_ohe, on="taxa_name")
    assert len(joined) == len(melt), "join changed the row count"
    return joined


def pooled(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    precision, recall, _ = precision_recall_curve(y, p)
    return float(auc(recall, precision)), float(average_precision_score(y, p))


def per_strain(df: pd.DataFrame) -> float:
    """Unweighted mean average precision over strains, our protocol's secondary metric."""
    scores = []
    for _, sub in df.groupby("taxa_name"):
        if sub.y_true.nunique() < 2:
            continue
        scores.append(average_precision_score(sub.y_true, sub.proba))
    return float(np.mean(scores))


# ---------------------------------------------------------------- run

def run(args) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    labels = load_labels(SF3)
    keep = pd.read_csv(SPLIT_TSV, sep="\t")["prestwick_ID"].tolist()
    labels = labels.loc[labels.index.intersection(keep)]
    ids = sorted(labels.index)

    folds_path = os.path.join(args.output_dir, "folds.csv")
    if os.path.exists(folds_path):
        folds = pd.read_csv(folds_path)
        print(f"reusing folds from {folds_path}")
    else:
        folds = make_folds(ids, args.k, args.fold_seed, args.random_folds)
        folds.to_csv(folds_path, index=False)
        print(f"wrote {folds_path}"
              + (f" (fold_seed={args.fold_seed}"
                 f"{', RANDOM, not scaffold-grouped' if args.random_folds else ''})"
                 if args.fold_seed is not None else ""))
    summary = folds.groupby("fold").agg(compounds=("prestwick_ID", "size"),
                                        scaffolds=("scaffold", "nunique"))
    print(summary.to_string())
    if args.random_folds:
        spanning = int((folds.groupby("scaffold").fold.nunique() > 1).sum())
        print(f"{len(folds)} compounds, {folds.scaffold.nunique()} scaffolds, "
              f"{spanning} of them span folds -- RANDOM split, NOT a generalization test, "
              f"for contrast only\n")
    else:
        assert folds.groupby("scaffold").fold.nunique().max() == 1, "a scaffold spans folds"
        print(f"{len(folds)} compounds, {folds.scaffold.nunique()} scaffolds, "
              f"no scaffold spans folds\n")
    if args.folds_only:
        return

    fold_of = folds.set_index("prestwick_ID").fold
    cfg = {"n_estimators": args.n_estimators, "max_depth": args.max_depth,
           "eta": args.eta, "subsample": args.subsample}
    deterministic = args.subsample == 1.0
    print(f"configuration {cfg}  deterministic={deterministic}  "
          f"{args.tree_method} on {args.device}\n")

    fits_path = os.path.join(args.output_dir, "fits.csv")
    done = pd.read_csv(fits_path) if os.path.exists(fits_path) else pd.DataFrame()
    have = set(map(tuple, done[["row", "fold"]].values)) if len(done) else set()

    for row in args.rows.split(","):
        blocks = ROWS[row]
        oof_path = os.path.join(args.output_dir, f"oof_{row}.csv")
        if all((row, k) in have for k in range(args.k)) and os.path.exists(oof_path):
            print(f"{row}: all {args.k} folds already done, skipping")
            continue

        joined = build_matrix(blocks, labels)
        feat_cols = [c for c in joined.columns
                     if c not in ("prestwick_ID", "label", "taxa_name")]
        joined["fold"] = joined.prestwick_ID.map(fold_of)
        assert joined.fold.notna().all(), "a compound has no fold"
        print(f"{row}: {len(feat_cols)} features, {len(joined)} pairs")

        oof = pd.read_csv(oof_path) if os.path.exists(oof_path) else None
        pieces = [] if oof is None else [oof]
        for k in range(args.k):
            if (row, k) in have and oof is not None and (oof.fold == k).any():
                continue
            tr = joined[joined.fold != k]
            te = joined[joined.fold == k]
            t0 = time.time()
            model = XGBClassifier(n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
                                  learning_rate=cfg["eta"], subsample=cfg["subsample"],
                                  objective="binary:logistic", tree_method=args.tree_method,
                                  device=args.device, base_score=0.5,
                                  random_state=args.seed, n_jobs=args.nthread)
            model.fit(tr[feat_cols], tr["label"].to_numpy())
            proba = model.predict_proba(te[feat_cols])[:, 1]
            minutes = (time.time() - t0) / 60
            prauc, ap = pooled(te["label"].to_numpy(), proba)
            print(f"  fold {k}: train {tr.prestwick_ID.nunique()} / test "
                  f"{te.prestwick_ID.nunique()} compounds, fold PR-AUC {prauc:.4f} "
                  f"({minutes:.1f} min)", flush=True)

            # Per-fold feature importance. The paper's claim is about whether the model
            # uses the GPT features, so that quantity needs a spread across folds just as
            # the score does. Costs nothing: the model is already fitted.
            imp_dir = os.path.join(args.output_dir, "importance")
            os.makedirs(imp_dir, exist_ok=True)
            gain = model.get_booster().get_score(importance_type="total_gain")
            (pd.DataFrame({"feature": list(gain), "total_gain": list(gain.values())})
             .sort_values("total_gain", ascending=False)
             .to_csv(os.path.join(imp_dir, f"{row}_fold{k}.csv"), index=False))

            piece = pd.DataFrame({"prestwick_ID": te.prestwick_ID.values,
                                  "taxa_name": te.taxa_name.values,
                                  "y_true": te["label"].to_numpy(),
                                  "proba": proba, "fold": k})
            pieces = [p for p in pieces if not (p.fold == k).any()] + [piece]
            pd.concat(pieces, ignore_index=True).sort_values(
                ["prestwick_ID", "taxa_name"]).to_csv(oof_path, index=False)

            rec = {"row": row, "fold": k, "n_features": len(feat_cols),
                   "n_train_compounds": int(tr.prestwick_ID.nunique()),
                   "n_test_compounds": int(te.prestwick_ID.nunique()),
                   "fold_prauc": prauc, "fold_ap": ap, "fit_minutes": round(minutes, 2),
                   "tree_method": args.tree_method, "device": args.device, **cfg}
            pd.DataFrame([rec]).to_csv(fits_path, mode="a", index=False,
                                       header=not os.path.exists(fits_path))
            have.add((row, k))
        del joined


# ---------------------------------------------------------------- aggregate

def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, draws: int, rng) -> dict:
    """Difference in pooled PR-AUC, resampling compounds with replacement."""
    assert (a.prestwick_ID.values == b.prestwick_ID.values).all()
    ids = a.prestwick_ID.unique()
    index = {c: np.flatnonzero(a.prestwick_ID.values == c) for c in ids}
    y = a.y_true.values
    pa, pb = a.proba.values, b.proba.values

    def diff(mask):
        return pooled(y[mask], pa[mask])[0] - pooled(y[mask], pb[mask])[0]

    point = diff(np.arange(len(y)))
    boot = np.array([diff(np.concatenate([index[c] for c in rng.choice(ids, len(ids), True)]))
                     for _ in range(draws)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    return {"diff": point, "lo": float(lo), "hi": float(hi),
            "se": float(boot.std(ddof=1)), "p": float(p)}


def aggregate(args) -> None:
    fits = pd.read_csv(os.path.join(args.output_dir, "fits.csv"))
    oof = {}
    for row in args.rows.split(","):
        path = os.path.join(args.output_dir, f"oof_{row}.csv")
        if not os.path.exists(path):
            continue
        d = pd.read_csv(path).sort_values(["prestwick_ID", "taxa_name"]).reset_index(drop=True)
        if d.fold.nunique() == args.k:
            oof[row] = d
    if not oof:
        print("no complete rows yet")
        return

    table = []
    for row, d in oof.items():
        prauc, ap = pooled(d.y_true.values, d.proba.values)
        f = fits[fits.row == row]
        table.append({"row": row, "n_features": int(f.n_features.iloc[0]),
                      "n_compounds": d.prestwick_ID.nunique(), "n_pairs": len(d),
                      "pooled_prauc": prauc, "pooled_ap": ap,
                      "per_strain_ap": per_strain(d),
                      "fit_minutes": round(float(f.fit_minutes.sum()), 1)})
    tab = pd.DataFrame(table).sort_values("pooled_prauc", ascending=False)
    tab.to_csv(os.path.join(args.output_dir, "table_scaffold_cv.csv"), index=False)
    print(tab.round(4).to_string(index=False))

    rng = np.random.default_rng(0)
    refs = [r for r in args.reference.split(",") if r in oof]
    pairs = []
    for ref in refs:
        for row in oof:
            if row == ref:
                continue
            res = paired_bootstrap(oof[row], oof[ref], args.draws, rng)
            pairs.append({"row": row, "vs": ref, **res})
    if pairs:
        pb = pd.DataFrame(pairs)
        pb.to_csv(os.path.join(args.output_dir, "paired_bootstrap.csv"), index=False)
        print(f"\npaired compound-level bootstrap, {args.draws} draws, "
              f"{len(next(iter(oof.values())).prestwick_ID.unique())} compounds")
        print(f"{'row':24}{'vs':18}{'diff':>9}{'95% CI':>22}{'SE':>9}{'p':>8}")
        for _, r in pb.sort_values(["vs", "diff"], ascending=[True, False]).iterrows():
            print(f"{r.row:24}{r['vs']:18}{r['diff']:+9.4f}  "
                  f"[{r.lo:+.4f}, {r.hi:+.4f}]{r.se:>9.4f}{r.p:>8.3f}")
        print(f"\nmedian SE {pb.se.median():.4f} -> smallest difference detectable at "
              f"80% power ~{2.80*pb.se.median():.4f}")
        print("(the single 120-compound split gives SE 0.0134 and ~0.0376; a cheap-config "
              "like-for-like test measured this design at 1.88x tighter, not 3.16x)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", default=DEFAULT_ROWS)
    ap.add_argument("--k", type=int, default=5, help="folds; 5 balances, 10 does not")
    ap.add_argument("--n_estimators", type=int, default=MOLE_BEST["n_estimators"])
    ap.add_argument("--max_depth", type=int, default=MOLE_BEST["max_depth"])
    ap.add_argument("--eta", type=float, default=MOLE_BEST["eta"])
    ap.add_argument("--subsample", type=float, default=MOLE_BEST["subsample"])
    ap.add_argument("--tree_method", default="exact", choices=["exact", "hist"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nthread", type=int, default=os.cpu_count())
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--reference", default="mole,rdkit")
    ap.add_argument("--output_dir", default="results_scaffold_cv")
    ap.add_argument("--fold_seed", type=int, default=None,
                    help="Shuffle the scaffold groups before packing, so the same "
                         "configuration can be scored on several different partitions. "
                         "Default None keeps the deterministic largest-first packing.")
    ap.add_argument("--random_folds", action="store_true",
                    help="Split compounds at random, ignoring scaffolds. Not a valid "
                         "generalization test; a contrast that measures what the scaffold "
                         "constraint costs. Needs --fold_seed.")
    ap.add_argument("--folds_only", action="store_true")
    ap.add_argument("--aggregate_only", action="store_true")
    args = ap.parse_args()
    if args.device == "cuda" and args.tree_method == "exact":
        ap.error("exact is CPU-only in XGBoost; use --tree_method hist with --device cuda")
    unknown = [r for r in args.rows.split(",") if r not in ROWS]
    if unknown:
        ap.error(f"unknown rows {unknown}; choose from {list(ROWS)}")
    if not args.aggregate_only:
        run(args)
    if not args.folds_only:
        aggregate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
