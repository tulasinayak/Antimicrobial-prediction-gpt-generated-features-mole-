"""MolE's original evaluation protocol, end to end, for all nine Table 1 representations.

Self-contained: imports nothing from this repository, so it can be pasted into a single
Kaggle cell. It re-implements MolE's pipeline directly from their published code
(rolayoalarcon/mole_antimicrobial_potential, workflow/01-03):

  labels      screen_results_info_SF3.xlsx, sheet "S3a. Adjusted p-values", adjusted
              p <= 0.05 counts as a hit; NaN compares False and so becomes a negative
  features    raw blocks joined on prestwick_ID, NaN -> 0, no scaling, no feature
              dropping; strain identity appended as alphabetically ordered one-hots
  rows        long format, compound x strain, strain-major, as MolE's get_split builds it
  split       the committed maier_scaffold_split.tsv, 957 / 120 / 120 compounds
  search      5 configurations drawn WITH REPLACEMENT per trial from
                  n_estimators {30,100,300,500,1000}  max_depth {5,10,50,100}
                  eta {0.3,0.1,0.05,1}                subsample {0.3,0.5,0.8,1.0}
              one independent random.choice per key, which is MolE's select_params
  fits        5 per configuration, no early stopping, no scale_pos_weight, base_score 0.5
  selection   highest mean validation PR-AUC among the trial's 5 configurations
  metric      pooled PR-AUC = sklearn auc(recall, precision) over all test pairs

Differences from MolE, both unavoidable here and both reported in the output:
  * tree_method is "hist", because CUDA has no "exact". MolE ran xgboost 1.6.2, whose
    default at this data size was "exact". On MolE's winning configuration the published
    value is 0.7798, reproduced at 0.7802 with "exact" and 0.7655 with "hist", so about
    0.015 of any shortfall is the tree method rather than the protocol.
  * MolE ran this procedure once and published one number. This repeats it five times
    and reports mean +/- SD, which is a superset of their protocol: their 0.7798 is one
    draw from the distribution printed below.

Configurations with subsample = 1.0 are deterministic (no row or column subsampling, so
the seed is never read); they are fitted once and the result counted for all five fits.

Every fit is appended to fits.csv, so an interrupted run resumes where it stopped.

Usage (Kaggle, GPU accelerator on):
    !python -u mole_protocol_standalone.py
    !python -u mole_protocol_standalone.py --smoke          # 5 minute pipeline test
    !python -u mole_protocol_standalone.py --aggregate_only
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import time

import numpy as np
import pandas as pd
import xgboost
from scipy import stats
from sklearn.metrics import auc, average_precision_score, precision_recall_curve
from xgboost import XGBClassifier

# ----------------------------------------------------------------------------- protocol

SPACE = {                                   # key order matters: it fixes the RNG sequence
    "n_estimators": [30, 100, 300, 500, 1000],
    "max_depth": [5, 10, 50, 100],
    "eta": [0.3, 0.1, 0.05, 1],
    "subsample": [0.3, 0.5, 0.8, 1.0],
}
N_CONFIGS, N_FITS = 5, 5

ROWS = {                                    # the nine Table 1 representations
    "mole_only": "mole",
    "rdkit_only": "chemdesc",
    "mole_plus_rdkit": "mole,chemdesc",
    "mole_plus_gpt-5.2": "mole,gpt:gpt-5.2",
    "mole_plus_gpt-5.1": "mole,gpt:gpt-5.1",
    "mole_plus_gpt-4o-mini": "mole,gpt:gpt-4o-mini",
    "mole_plus_gpt-4.1-mini": "mole,gpt:gpt-4.1-mini",
    "mole_plus_gpt-4o": "mole,gpt:gpt-4o",
    "mole_plus_gpt-4.1": "mole,gpt:gpt-4.1",
}

# ---------------------------------------------------------------------------- file paths

BASENAMES = {
    "mole": "maier_mole_representation_with_id.tsv",
    "chemdesc": "maier_chemdesc_representation.tsv",
    "split": "maier_scaffold_split.tsv",
    "sf3": "screen_results_info_SF3.xlsx",
}
SEARCH_ROOTS = ["/kaggle/input", "data", "."]


def find_file(basename: str) -> str:
    """Locate an input anywhere under the search roots.

    Kaggle silently decompresses .gz members of an uploaded dataset, so a file committed
    as x.tsv.gz arrives as x.tsv. Both spellings are accepted, newest match first.
    """
    hits = _glob_roots([basename, basename + ".gz"])
    if not hits:
        raise FileNotFoundError(
            f"{basename} not found under {SEARCH_ROOTS}. Attach the dataset that holds the "
            f"raw MolE inputs and the GPT feature CSVs.")
    return sorted(hits, key=os.path.getmtime)[-1]


def find_gpt_file(model: str) -> str:
    hits = sorted(_glob_roots([f"*_{model}_freeform.csv"]))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected exactly one *_{model}_freeform.csv, found {hits}")
    return hits[0]


def _glob_roots(patterns: list[str]) -> list[str]:
    """Match patterns under every search root, deduplicated by real path.

    The roots overlap (".": everything), so the same file is reached by several spellings;
    without realpath they would survive set() as distinct strings and look like duplicates.
    """
    seen: dict[str, str] = {}
    for root in SEARCH_ROOTS:
        if not os.path.isdir(root):
            continue
        for pattern in patterns:
            for hit in glob.glob(os.path.join(root, "**", pattern), recursive=True):
                seen.setdefault(os.path.realpath(hit), hit)
    return list(seen.values())


# ------------------------------------------------------------------------- data pipeline

def load_labels(cutoff: float = 0.05) -> pd.DataFrame:
    """Compound x strain binary matrix, as MolE's 01.prepare_training_data builds it."""
    screen = pd.read_excel(find_file(BASENAMES["sf3"]), sheet_name="S3a. Adjusted p-values")
    screen = screen.drop(columns=["chemical_name", "drug_class", "n_hit"])
    screen = screen.set_index("prestwick_ID")
    # MolE uses <=, and NaN p-values compare False, so they become negatives.
    return (screen <= cutoff).astype(int)


def load_block(name: str) -> pd.DataFrame:
    """One feature block indexed by prestwick_ID: mole, chemdesc, or gpt:<model>."""
    if name == "mole":
        df = pd.read_csv(find_file(BASENAMES["mole"]), sep="\t").set_index("prestwick_ID")
        return df[[str(i) for i in range(1000)]].add_prefix("mole_")
    if name == "chemdesc":
        df = pd.read_csv(find_file(BASENAMES["chemdesc"]), sep="\t").set_index("prestwick_ID")
        return df[~df.index.duplicated()]
    if name.startswith("gpt:"):
        df = pd.read_csv(find_gpt_file(name.split(":", 1)[1])).set_index("prestwick_ID")
        # Numeric descriptors only; metadata such as ProductName or input is text.
        return df.select_dtypes(include="number").add_prefix("gpt_")
    raise ValueError(f"unknown feature block {name!r}")


def get_split(features: pd.DataFrame, labels: pd.DataFrame, split: pd.Series) -> dict:
    """Port of MolE's get_split: same row order (strain-major) and column order."""
    strains = list(labels.columns)
    # OneHotEncoder orders categories alphabetically; reproduce that column order.
    taxa_ohe = pd.DataFrame(
        (np.array(strains)[:, None] == np.array(sorted(strains))[None, :]).astype(float),
        index=strains, columns=[f"strain_{s}" for s in sorted(strains)])

    melt = labels.unstack().reset_index().rename(columns={0: "label", "level_0": "taxa_name"})
    features = features.copy()
    features.columns = [str(c) for c in features.columns]
    features = features.fillna(0)

    joined = melt.join(features, on="prestwick_ID").join(taxa_ohe, on="taxa_name")
    assert joined.shape[0] == melt.shape[0]

    out = {}
    for name in ("train", "valid", "test"):
        ids = split.index[split == name]
        part = joined.loc[joined["prestwick_ID"].isin(ids)]
        out[name] = (part.drop(columns=["prestwick_ID", "label", "taxa_name"]),
                     part["label"].to_numpy())
    return out


def pooled_prauc(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    precision, recall, _ = precision_recall_curve(y, p)
    return float(auc(recall, precision)), float(average_precision_score(y, p))


# ------------------------------------------------------------------------------ the loop

def configs_for(trial: int) -> list[dict]:
    """MolE's select_params: one independent random.choice per key, with replacement."""
    rng = random.Random(trial)
    return [{k: rng.choice(v) for k, v in SPACE.items()} for _ in range(N_CONFIGS)]


def fit_one(data: dict, cfg: dict, seed: int, device: str, nthread: int) -> dict:
    X_tr, y_tr = data["train"]
    model = XGBClassifier(
        n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
        learning_rate=cfg["eta"], subsample=cfg["subsample"],
        objective="binary:logistic",
        tree_method="hist",      # CUDA supports hist only; MolE's 1.6.2 default was exact
        device=device,
        base_score=0.5,          # xgboost >= 2 would otherwise estimate it from the labels
        random_state=seed, n_jobs=nthread)
    model.fit(X_tr, y_tr)        # no early stopping, no eval_set, no scale_pos_weight
    out = {}
    for name in ("valid", "test"):
        X, y = data[name]
        prauc, ap = pooled_prauc(y, model.predict_proba(X)[:, 1])
        out[f"{name}_prauc"], out[f"{name}_ap"] = prauc, ap
    return out


def run(args) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    fits_path = os.path.join(args.output_dir, "fits.csv")
    done = pd.read_csv(fits_path) if os.path.exists(fits_path) else pd.DataFrame()
    have = set(map(tuple, done[["row", "trial", "config", "fit"]].values)) if len(done) else set()
    if have:
        print(f"resuming: {len(have)} fits already recorded", flush=True)

    labels = load_labels()
    split = pd.read_csv(find_file(BASENAMES["split"]), sep="\t", index_col="prestwick_ID")["split"]
    print(f"labels {labels.shape[0]} compounds x {labels.shape[1]} strains | "
          f"split {split.value_counts().to_dict()} | xgboost {xgboost.__version__}", flush=True)

    trials = [int(t) for t in args.trials.split(",")]
    for row in args.rows.split(","):
        blocks = ROWS[row].split(",")
        features = pd.concat([load_block(b) for b in blocks], axis=1, join="outer")
        data = get_split(features, labels, split)
        print(f"\n--- {row}: {data['train'][0].shape[1]} features, "
              f"train {data['train'][0].shape[0]} rows", flush=True)
        cache: dict = {}
        for k in trials:
            for i, cfg in enumerate(configs_for(k)):
                if args.smoke:
                    cfg = {**cfg, "n_estimators": 10, "max_depth": min(cfg["max_depth"], 5)}
                deterministic = cfg["subsample"] == 1.0
                for f in range(N_FITS):
                    if (row, k, i, f) in have:
                        continue
                    key = tuple(sorted(cfg.items()))
                    if deterministic and key in cache:
                        res, minutes = cache[key], 0.0
                    else:
                        started = time.time()
                        # Seed is distinct per (trial, config, fit) and only has an effect
                        # when subsample < 1; see `deterministic` above.
                        res = fit_one(data, cfg, seed=1000 * k + 10 * i + f,
                                      device=args.device, nthread=args.nthread)
                        minutes = (time.time() - started) / 60
                        if deterministic:
                            cache[key] = res
                    rec = {"row": row, "trial": k, "config": i, "fit": f, **cfg,
                           "deterministic": deterministic, **res,
                           "fit_minutes": round(minutes, 2)}
                    pd.DataFrame([rec]).to_csv(fits_path, mode="a", index=False,
                                               header=not os.path.exists(fits_path))
                    have.add((row, k, i, f))
                    print(f"{row} t{k} c{i} f{f}: val {res['valid_prauc']:.4f} "
                          f"test {res['test_prauc']:.4f} ({minutes:.1f} min) {cfg}", flush=True)


# ----------------------------------------------------------------------------- the table

def aggregate(args) -> None:
    fits = pd.read_csv(os.path.join(args.output_dir, "fits.csv"))

    per_cfg = fits.groupby(["row", "trial", "config"]).agg(
        val=("valid_prauc", "mean"), test=("test_prauc", "mean"), n=("fit", "size"),
        n_estimators=("n_estimators", "first"), max_depth=("max_depth", "first"),
        eta=("eta", "first"), subsample=("subsample", "first")).reset_index()
    complete = per_cfg[per_cfg.n == N_FITS]

    # Selection: best mean validation PR-AUC among the trial's five configurations.
    best = (complete.sort_values(["row", "trial", "val"], ascending=[True, True, False])
            .groupby(["row", "trial"]).head(1)
            .merge(complete.groupby(["row", "trial"]).size().rename("n_configs").reset_index()))
    best = best[best.n_configs == N_CONFIGS]
    best.to_csv(os.path.join(args.output_dir, "selected_per_trial.csv"), index=False)

    table = pd.DataFrame([
        {"row": row, "n_trials": len(g),
         "val_mean": g.val.mean(), "val_sd": g.val.std(ddof=1),
         "test_mean": g.test.mean(), "test_sd": g.test.std(ddof=1),
         "test_min": g.test.min(), "test_max": g.test.max()}
        for row, g in best.groupby("row", sort=False)])

    # Paired against mole_only on the same trials, so the shared configurations cancel.
    wide = best.pivot(index="trial", columns="row", values="test")
    if "mole_only" in wide:
        for r in wide.columns.drop("mole_only"):
            pair = wide[["mole_only", r]].dropna()
            if len(pair) >= 2:
                d = pair[r] - pair["mole_only"]
                table.loc[table.row == r, "diff_vs_mole"] = d.mean()
                table.loc[table.row == r, "diff_sd"] = d.std(ddof=1)
                table.loc[table.row == r, "wins_vs_mole"] = f"{int((d > 0).sum())}/{len(d)}"
                table.loc[table.row == r, "p_paired_t"] = stats.ttest_rel(
                    pair[r], pair["mole_only"]).pvalue
    table = table.sort_values("test_mean", ascending=False)
    table.to_csv(os.path.join(args.output_dir, "table_mole_protocol.csv"), index=False)

    pd.set_option("display.width", 240)
    print("\n=== MolE's protocol, mean +/- SD over trials (pooled PR-AUC, hist) ===")
    print(table.round(4).to_string(index=False))
    print("\n=== selected configuration per trial ===")
    print(best[["row", "trial", "config", "n_estimators", "max_depth", "eta", "subsample",
                "val", "test"]].round(4).to_string(index=False))
    print("\nMolE published 0.7798 with n_estimators=1000, max_depth=100, eta=0.1, "
          "subsample=1.0 on exact trees.")
    drawn = {tuple(sorted(c.items())) for k in sorted(fits.trial.unique())
             for c in configs_for(int(k))}
    winner = tuple(sorted({"n_estimators": 1000, "max_depth": 100,
                           "eta": 0.1, "subsample": 1.0}.items()))
    print(f"That configuration was drawn in these trials: {winner in drawn}")


def assert_gpu() -> None:
    """Fail fast if the accelerator is off.

    XGBoost falls back to the CPU with a warning rather than an error when no GPU is
    visible, which would turn a 5 hour run into a 45 hour one without saying so.
    """
    import warnings
    assert int(xgboost.__version__.split(".")[0]) >= 2, "device='cuda' needs xgboost >= 2"
    X = np.random.rand(2000, 20)
    y = (X[:, 0] > 0.5).astype(int)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        xgboost.train({"tree_method": "hist", "device": "cuda",
                       "objective": "binary:logistic"}, xgboost.DMatrix(X, label=y), 10)
    fell_back = [str(w.message) for w in caught if "GPU" in str(w.message)]
    assert not fell_back, ("XGBoost fell back to the CPU: turn on a GPU accelerator, or "
                           f"pass --device cpu deliberately.\n{fell_back}")
    print("GPU training confirmed", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", default=",".join(ROWS))
    ap.add_argument("--trials", default="0,1,2,3,4")
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--nthread", type=int, default=os.cpu_count())
    ap.add_argument("--output_dir", default="results/mole_protocol_trials_table1")
    ap.add_argument("--smoke", action="store_true",
                    help="10 trees, depth <= 5: tests the pipeline in a few minutes.")
    ap.add_argument("--aggregate_only", action="store_true")
    args = ap.parse_args()
    if args.device == "cuda" and not args.aggregate_only:
        assert_gpu()
    if not args.aggregate_only:
        run(args)
    aggregate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
