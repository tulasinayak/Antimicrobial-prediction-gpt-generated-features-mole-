"""Sebastian's fine-grained search around MolE's configuration, reported honestly.

Two questions, answered separately.

1. Does max_depth matter near 100? Reading the booster back after a depth-100 fit shows
   the deepest tree reaches 55 levels, so a cap of 80 or 120 cannot bind and the models
   must be identical. This prints the test scores at 80, 100 and 120 on MolE's own split
   at full precision, so the claim rests on the numbers rather than on the argument.

2. Does the learning rate matter? eta 0.05 and 0.15 against the 0.1 baseline, both at
   depth 100 and 1000 trees, over the same five scaffold splits. Because the splits are
   shared and every fit is deterministic, the comparison is paired: the difference is
   taken split by split, which removes the split-to-split variation that otherwise swamps
   everything at this sample size.

    python -I revision_outputs/scripts/finegrain_report.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "revision_outputs", "finegrain_mole.md")
BASE = "results/repeated_splits_mole/splits.csv"
DEPTHS = {80: "results/finegrain_mole_d80/splits.csv",
          120: "results/finegrain_mole_d120/splits.csv"}
ETAS = {0.05: "results/finegrain_mole_eta0.05/splits.csv",
        0.15: "results/finegrain_mole_eta0.15/splits.csv"}


def read(rel: str) -> pd.DataFrame | None:
    p = os.path.join(ROOT, rel)
    return pd.read_csv(p) if os.path.exists(p) else None


def main() -> int:
    base = read(BASE)
    if base is None:
        print("the eta 0.1 baseline is missing")
        return 1
    b_orig = float(base[base.split_id == "original"].test_prauc.iloc[0])

    L = ["# Fine-grained search around MolE's configuration\n",
         "MolE only, around 1000 trees / `max_depth` 100 / `eta` 0.1, `subsample` 1.0, "
         "`tree_method = exact` on CPU.\n",
         "## 1. Tree depth near 100\n",
         "A depth-100 fit grows its deepest tree to 55 levels, mean 41, so a cap of 80 or "
         "120 never binds. The fits below are on MolE's own split, printed at full "
         "precision.\n",
         "| max_depth | Test PR-AUC |", "|---|---|",
         f"| 100 (baseline) | {b_orig!r} |"]
    same = []
    for d, rel in DEPTHS.items():
        got = read(rel)
        if got is None:
            L.append(f"| {d} | pending |")
            continue
        v = float(got[got.split_id == "original"].test_prauc.iloc[0])
        L.append(f"| {d} | {v!r} |")
        same.append((d, v == b_orig))
    if same:
        verdict = ("identical to the last digit" if all(s for _, s in same)
                   else "NOT identical, which contradicts the depth measurement")
        L.append(f"\nResult: {verdict}. Varying `max_depth` above roughly 55 changes "
                 "nothing at all, so that part of the finer grid can be skipped.\n")

    L += ["## 2. Learning rate\n",
          "Each learning rate over the same five scaffold splits, so differences are "
          "paired split by split.\n",
          "| eta | Val. PR-AUC | Test PR-AUC | Paired diff vs 0.1 | SE | t |",
          "|---|---|---|---|---|---|",
          f"| 0.1 (baseline) | {base.valid_prauc.mean():.4f} ± "
          f"{base.valid_prauc.std(ddof=1):.4f} | {base.test_prauc.mean():.4f} ± "
          f"{base.test_prauc.std(ddof=1):.4f} | - | - | - |"]
    per_split = {"0.1": base.set_index("split_id").test_prauc}
    for e, rel in sorted(ETAS.items()):
        got = read(rel)
        if got is None or len(got) < 5:
            n = 0 if got is None else len(got)
            L.append(f"| {e:g} | pending ({n}/5 splits) | | | | |")
            continue
        m = got.set_index("split_id").test_prauc
        per_split[f"{e:g}"] = m
        diff = (m - per_split["0.1"]).dropna()
        mean, se = diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff))
        L.append(f"| {e:g} | {got.valid_prauc.mean():.4f} ± "
                 f"{got.valid_prauc.std(ddof=1):.4f} | {got.test_prauc.mean():.4f} ± "
                 f"{got.test_prauc.std(ddof=1):.4f} | {mean:+.4f} | {se:.4f} | "
                 f"{mean / se:+.2f} |")

    if len(per_split) > 1:
        w = pd.DataFrame(per_split)
        order = ["original", "seed1", "seed2", "seed3", "seed4"]
        w = w.reindex([s for s in order if s in w.index])
        L += ["\nPer-split test PR-AUC:\n",
              "| Split | " + " | ".join(f"eta {c}" for c in w.columns) + " |",
              "|---" * (len(w.columns) + 1) + "|"]
        for s, row in w.iterrows():
            L.append(f"| {s} | " + " | ".join(
                f"{v:.4f}" if pd.notna(v) else "-" for v in row) + " |")

    L.append("\nA paired t on five splits has four degrees of freedom, so |t| must exceed "
             "2.78 for significance at the 5% level. Treat anything below that as no "
             "evidence of a difference, not as a small difference.\n")

    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    print(f"wrote {OUT}\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
