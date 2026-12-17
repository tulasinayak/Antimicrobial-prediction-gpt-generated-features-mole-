"""Sebastian's variance proposal, literally: fix the configuration, vary the scaffold split.

"maybe once the hyperparameters are selected, we can then vary the scaffold split, and run
additional 4 times per method (5 in total), and take the variance over this"

So: the configuration is selected once, on MolE's committed split, by the fixed grid
(scripts/run_fixed_grid.py). It is then held fixed while the split is redrawn. MolE's own
split is one of the five and the other four are generated here, each with the same shape,
957 train / 120 validation / 120 test, and the same discipline, no Bemis-Murcko scaffold
appearing in more than one part.

This differs from scripts/run_scaffold_cv.py, which partitions all 1197 compounds into
five disjoint folds. Both answer "how much does the score move when the split changes";
this one keeps the original three-way shape, so a validation PR-AUC exists for every
split and both columns of the paper's table get a standard deviation.

With subsample and colsample_bytree at 1.0 each fit is deterministic, so one fit per split
is enough: the spread reported is entirely the spread of the split, with no fit noise.

    python -I scripts/run_repeated_splits.py --row mole_only \
        --n_estimators 1000 --max_depth 100 --eta 0.1 --output_dir results/repeated_splits_mole
"""

from __future__ import annotations

import argparse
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
from run_scaffold_cv import murcko_scaffolds  # noqa: E402

N_VALID = N_TEST = 120


def scaffold_split(ids: list[str], seed: int, scaf: pd.Series) -> pd.Series:
    """A fresh 957/120/120 scaffold split, groups kept whole.

    Groups are visited in a shuffled order and packed into test, then validation, until
    each reaches its target. A group that would overshoot is skipped rather than broken,
    so the two held-out parts land at or just under 120 and no scaffold is ever split.
    """
    groups = {}
    for cid in ids:
        groups.setdefault(scaf[cid], []).append(cid)
    order = sorted(groups)
    rng = np.random.default_rng(seed)
    order = [order[i] for i in rng.permutation(len(order))]

    assign: dict[str, str] = {}
    for part, target in (("test", N_TEST), ("valid", N_VALID)):
        n = 0
        for g in order:
            members = groups[g]
            if members[0] in assign or n + len(members) > target:
                continue
            for cid in members:
                assign[cid] = part
            n += len(members)
    out = pd.Series({cid: assign.get(cid, "train") for cid in ids}, name="split")
    out.index.name = "prestwick_ID"
    return out


def evaluate(features: pd.DataFrame, labels: pd.DataFrame, split: pd.Series,
             cfg: dict, device: str, nthread: int, tree_method: str) -> dict:
    data = get_split(features, labels, split)
    X_tr, y_tr, _ = data["train"]
    model = XGBClassifier(n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
                          learning_rate=cfg["eta"], subsample=cfg["subsample"],
                          objective="binary:logistic", tree_method=tree_method,
                          **device_kwargs(device), base_score=0.5,
                          random_state=1234, n_jobs=nthread)
    t0 = time.time()
    model.fit(X_tr, y_tr)
    out = {"fit_minutes": round((time.time() - t0) / 60, 2),
           "n_train": int(data["train"][2].prestwick_ID.nunique()),
           "n_valid": int(data["valid"][2].prestwick_ID.nunique()),
           "n_test": int(data["test"][2].prestwick_ID.nunique())}
    for name in ("valid", "test"):
        X, y, _ = data[name]
        m = metrics(y, model.predict_proba(X)[:, 1])
        out[f"{name}_prauc"] = m["prauc_trapz"]
        out[f"{name}_ap"] = m["average_precision"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--row", default="mole_only", help=f"one of: {', '.join(ROWS)}")
    ap.add_argument("--n_estimators", type=int, required=True)
    ap.add_argument("--max_depth", type=int, required=True)
    ap.add_argument("--eta", type=float, required=True)
    ap.add_argument("--subsample", type=float, default=1.0)
    ap.add_argument("--seeds", default="1,2,3,4",
                    help="Seeds for the extra splits. MolE's own split is always included "
                         "as the fifth, so the default gives his 5 in total.")
    ap.add_argument("--tree_method", default="exact", choices=["exact", "hist"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--nthread", type=int, default=os.cpu_count())
    ap.add_argument("--output_dir", default="results/repeated_splits")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    cfg = {"n_estimators": args.n_estimators, "max_depth": args.max_depth,
           "eta": args.eta, "subsample": args.subsample}
    path = os.path.join(args.output_dir, "splits.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    have = set(done["split_id"]) if len(done) else set()

    labels = load_labels(SF3)
    features = pd.concat([load_block(b) for b in ROWS[args.row].split(",")],
                         axis=1, join="outer")
    original = pd.read_csv(SPLIT_TSV, sep="\t", index_col="prestwick_ID")["split"]
    ids = sorted(labels.index)
    scaf = murcko_scaffolds(ids)
    print(f"{args.row}: configuration {cfg}, {args.tree_method} on {args.device}\n", flush=True)

    jobs = [("original", original)]
    for s in (int(x) for x in args.seeds.split(",") if x.strip()):
        jobs.append((f"seed{s}", scaffold_split(ids, s, scaf)))

    for split_id, split in jobs:
        if split_id in have:
            print(f"{split_id}: already done, skipping", flush=True)
            continue
        # The guarantee that makes this a fair repeat of the original design.
        parts = split.groupby(split).size().to_dict()
        spanning = int((pd.DataFrame({"s": scaf.reindex(split.index), "p": split})
                        .groupby("s").p.nunique() > 1).sum())
        assert spanning == 0, f"{split_id}: {spanning} scaffolds span parts"
        res = evaluate(features, labels, split, cfg, args.device, args.nthread,
                       args.tree_method)
        rec = {"row": args.row, "split_id": split_id, **cfg, **res}
        pd.DataFrame([rec]).to_csv(path, mode="a", index=False,
                                   header=not os.path.exists(path))
        print(f"  {split_id:9s} train/valid/test {parts.get('train')}/{parts.get('valid')}/"
              f"{parts.get('test')}  valid {res['valid_prauc']:.4f}  "
              f"test {res['test_prauc']:.4f}  ({res['fit_minutes']:.1f} min)", flush=True)

    d = pd.read_csv(path)
    print(f"\n{args.row}, {len(d)} splits, configuration fixed throughout:")
    print(d[["split_id", "n_train", "n_valid", "n_test", "valid_prauc", "test_prauc"]]
          .round(4).to_string(index=False))
    for col in ("valid_prauc", "test_prauc"):
        print(f"  {col:12s} mean {d[col].mean():.4f}  SD {d[col].std(ddof=1):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
