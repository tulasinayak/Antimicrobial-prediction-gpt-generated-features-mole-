"""Sebastian's fine-grained search, every row that has been run, in one table.

He asked whether a finer search around MolE's published configuration would let some of the
methods benefit. MolE itself did not, so the question only has an answer once the other rows
are tried. This collects whatever has been run so far and reports it the same way for each
row, pending rows included, so the table is safe to rebuild mid-queue.

Two questions, kept apart.

1. Tree depth. A depth-100 fit on MolE grows its deepest tree to 55 levels, so a cap of 80 or
   120 cannot bind, and depth 80, 100 and 120 gave bit-identical models. Rows with extra
   features could in principle grow deeper trees, so for those the claim is tested rather
   than assumed: one fit at depth 80 on MolE's own split, compared at full precision with the
   depth-100 fit already in results/repeated_splits_<row>.

2. Learning rate. eta 0.05 and 0.15 against the 0.1 baseline, both at depth 100 and 1000
   trees, over the same five scaffold splits. The splits are shared and every fit is
   deterministic, so the comparison is paired: the difference is taken split by split, which
   removes the split-to-split variation that otherwise swamps everything at this sample size.

With five splits a paired t has four degrees of freedom, so |t| must exceed 2.78 to mean
anything at the 5% level. Everything below that is reported as no evidence of a difference.

    python -I revision_outputs/scripts/make_finegrain_table.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "revision_outputs", "finegrain_all_rows.md")

# Display order: the rows already answered, then the rows the queue is working through, then
# the ones still on the stack. A row with nothing run is simply left out of the tables.
ORDER = ["mole_only", "mole_plus_gpt-5.2", "mole_plus_gpt-5.1", "mole_plus_gpt-4.1",
         "mole_plus_gpt-4.1-mini", "mole_plus_gpt-4o", "mole_plus_gpt-4o-mini",
         "mole_plus_rdkit", "rdkit_only"]
LABEL = {"mole_only": "MolE", "mole_plus_rdkit": "MolE + RDKit",
         "rdkit_only": "RDKit descriptors"}
# The eta 0.1 baselines, and the fine-grained directory stems. mole_only predates the
# convention and keeps its shorter names.
BASE = {"mole_only": "results/repeated_splits_mole"}
STEM = {"mole_only": "results/finegrain_mole"}
ETAS = (0.05, 0.15)
T_CRIT = 2.78  # four degrees of freedom, two-sided, 5%


def label(row: str) -> str:
    if row in LABEL:
        return LABEL[row]
    return "MolE + GPT-" + row[len("mole_plus_gpt-"):]


def base_dir(row: str) -> str:
    return BASE.get(row, f"results/repeated_splits_{row}")


def stem(row: str) -> str:
    return STEM.get(row, f"results/finegrain_{row}")


def read(rel: str) -> pd.DataFrame | None:
    """Read a run, checking it really is the configuration the filename claims."""
    path = os.path.join(ROOT, rel, "splits.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    assert (df.n_estimators == 1000).all(), f"{rel}: not 1000 trees"
    assert (df.subsample == 1.0).all(), f"{rel}: subsample is not 1.0, fits are not deterministic"
    return df


def orig(df: pd.DataFrame) -> float:
    return float(df[df.split_id == "original"].test_prauc.iloc[0])


def main() -> int:
    L = ["# Fine-grained search around MolE's configuration, all rows run so far\n",
         "Around 1000 trees / `max_depth` 100 / `eta` 0.1, `subsample` 1.0, "
         "`tree_method = exact` on CPU. Every row uses the same five scaffold splits as the "
         "main table, so each learning rate is compared with the 0.1 baseline split by "
         f"split. A paired t on five splits has four degrees of freedom, so |t| must exceed "
         f"{T_CRIT} for significance at the 5% level; below that the honest reading is no "
         "evidence of a difference, not a small difference.\n",
         "## 1. Tree depth\n",
         "A depth-100 fit on MolE grows its deepest tree to 55 levels, mean 41, so a cap of "
         "80 or 120 never binds. Rows with extra features could in principle grow deeper "
         "trees, so each is checked rather than assumed: one fit at depth 80 on MolE's own "
         "split, against the depth-100 fit of the same row, at full precision.\n",
         "| Row | Depth 100 test PR-AUC | Depth 80 | Depth 120 | Cap binds? |",
         "|---|---|---|---|---|"]

    for row in ORDER:
        b = read(base_dir(row))
        if b is None:
            continue
        hundred = orig(b)
        cells, checked = [], []
        for d in (80, 120):
            got = read(f"{stem(row)}_d{d}")
            if got is None:
                cells.append("not run")
                continue
            assert (got.max_depth == d).all(), f"{stem(row)}_d{d}: wrong max_depth"
            v = orig(got)
            cells.append(f"{v!r}")
            checked.append(v == hundred)
        verdict = ("no, identical" if checked and all(checked)
                   else "YES, the models differ" if checked
                   else "not checked")
        L.append(f"| {label(row)} | {hundred!r} | {cells[0]} | {cells[1]} | {verdict} |")

    L += ["\n## 2. Learning rate\n",
          "| Row | eta | Val. PR-AUC | Test PR-AUC | Paired diff vs 0.1 | SE | t | Better on |",
          "|---|---|---|---|---|---|---|---|"]

    verdicts = []
    for row in ORDER:
        b = read(base_dir(row))
        if b is None:
            continue
        assert (b.max_depth == 100).all() and (b.eta == 0.1).all(), \
            f"{base_dir(row)} is not the 1000/100/0.1 baseline"
        base_test = b.set_index("split_id").test_prauc
        L.append(f"| **{label(row)}** | 0.1 (baseline) | {b.valid_prauc.mean():.4f} ± "
                 f"{b.valid_prauc.std(ddof=1):.4f} | {b.test_prauc.mean():.4f} ± "
                 f"{b.test_prauc.std(ddof=1):.4f} | - | - | - | - |")
        best = [(0.1, float(b.test_prauc.mean()), 0.0, None)]
        for e in ETAS:
            got = read(f"{stem(row)}_eta{e:g}")
            if got is None:
                L.append(f"| | {e:g} | not run | | | | | |")
                continue
            assert (got.max_depth == 100).all(), f"{stem(row)}_eta{e:g}: wrong max_depth"
            if len(got) < 5:
                L.append(f"| | {e:g} | running, {len(got)}/5 splits | | | | | |")
                continue
            m = got.set_index("split_id").test_prauc
            diff = (m - base_test).dropna()
            mean = float(diff.mean())
            se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
            t = mean / se if se else float("nan")
            L.append(f"| | {e:g} | {got.valid_prauc.mean():.4f} ± "
                     f"{got.valid_prauc.std(ddof=1):.4f} | {got.test_prauc.mean():.4f} ± "
                     f"{got.test_prauc.std(ddof=1):.4f} | {mean:+.4f} | {se:.4f} | "
                     f"{t:+.2f} | {(diff > 0).sum()}/5 splits |")
            best.append((e, float(got.test_prauc.mean()), mean, t))

        done = [x for x in best if x[0] == 0.1 or x[3] is not None]
        if len(done) > 1:
            top = max(done, key=lambda x: x[1])
            if top[0] == 0.1:
                verdicts.append(f"- **{label(row)}**: 0.1 is already the best of the three on "
                                "test. Nothing to change.")
            elif abs(top[3]) > T_CRIT:
                verdicts.append(f"- **{label(row)}**: eta {top[0]:g} is better by "
                                f"{top[2]:+.4f} with t = {top[3]:+.2f}, which clears "
                                f"{T_CRIT}. This one is real.")
            else:
                verdicts.append(f"- **{label(row)}**: eta {top[0]:g} has the highest test "
                                f"mean, but only by {top[2]:+.4f} with t = {top[3]:+.2f}, "
                                f"short of {T_CRIT}. No evidence of a difference, so 0.1 "
                                "stands.")

    if verdicts:
        L += ["\n## 3. Does any row benefit?\n"] + verdicts
        L.append("\nValidation is the only selector available without peeking at test, and on "
                 "this data it does not predict test: across the 24-cell grid, validation and "
                 "test ranks correlate -0.20 for MolE and -0.43 for MolE + GPT-5.2. So a row "
                 "is only worth moving off 0.1 if it clears the significance bar on test and "
                 "validation agrees, and that should be said plainly either way.\n")

    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"wrote {OUT}\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
