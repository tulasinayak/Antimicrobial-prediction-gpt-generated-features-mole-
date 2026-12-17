"""The main table: every representation at one configuration, across five scaffold splits.

Sebastian's B, literally. The configuration is MolE's published winner, 1000 trees /
depth 100 / eta 0.1 with subsample fixed at 1.0, held fixed for every row. The split is
then redrawn: MolE's own committed split plus four fresh scaffold splits of the same
957 / 120 / 120 shape, no Bemis-Murcko scaffold appearing in two parts.

One configuration for all rows is the point. Letting each row's own grid pick its
configuration made the rows incomparable: the grid chose depth 5 for MolE + GPT-5.2 and
depth 10 for RDKit, so the gaps between rows mixed representation with configuration. Here
nothing varies between rows except the features, which is the comparison the claim needs.

Each fit is deterministic, so the spread across the five splits carries no fit noise: it
is entirely how much the score depends on which compounds were held out.

    python -I revision_outputs/scripts/make_common_config_table.py
"""

from __future__ import annotations

import glob
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "revision_outputs", "common_config_table.md")
CSV = os.path.join(ROOT, "revision_outputs", "common_config_table.csv")

CFG = {"n_estimators": 1000, "max_depth": 100, "eta": 0.1}
ORDER = ["mole_only", "mole_plus_gpt-5.2", "mole_plus_gpt-5.1", "mole_plus_gpt-4.1",
         "mole_plus_gpt-4.1-mini", "mole_plus_gpt-4o", "mole_plus_gpt-4o-mini",
         "mole_plus_rdkit", "rdkit_only"]
LABEL = {"mole_only": "MolE", "mole_plus_rdkit": "MolE + RDKit",
         "rdkit_only": "RDKit descriptors"}


def label(row: str) -> str:
    if row in LABEL:
        return LABEL[row]
    if row.startswith("mole_plus_gpt-"):
        return "MolE + GPT-" + row[len("mole_plus_gpt-"):]
    return row
PUBLISHED = (0.7009655554019908, 0.7797609717204966)


def collect() -> pd.DataFrame:
    frames = []
    for d in sorted(glob.glob(os.path.join(ROOT, "results", "repeated_splits_*"))):
        f = os.path.join(d, "splits.csv")
        if os.path.exists(f):
            frames.append(pd.read_csv(f))
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)
    # Guard: a row fitted at any other configuration does not belong in this table.
    for k, v in CFG.items():
        bad = d[d[k] != v]
        if len(bad):
            raise SystemExit(f"{len(bad)} fits are not at {CFG}: "
                             f"{sorted(set(bad.row))}; fix the inputs")
    return d.drop_duplicates(subset=["row", "split_id"])


def main() -> int:
    d = collect()
    if d.empty:
        print("no repeated-split results yet")
        return 0

    recs = []
    for row in [r for r in ORDER if r in set(d.row)] + \
               [r for r in sorted(set(d.row)) if r not in ORDER]:
        g = d[d.row == row].sort_values("split_id")
        rec = {"row": row, "label": label(row), "n_splits": len(g),
               "valid_mean": g.valid_prauc.mean(), "test_mean": g.test_prauc.mean()}
        if len(g) > 1:
            rec["valid_sd"] = g.valid_prauc.std(ddof=1)
            rec["test_sd"] = g.test_prauc.std(ddof=1)
        orig = g[g.split_id == "original"]
        if len(orig):
            rec["test_original"] = float(orig.test_prauc.iloc[0])
            rec["valid_original"] = float(orig.valid_prauc.iloc[0])
        rec["splits"] = ", ".join(f"{v:.4f}" for v in g.test_prauc)
        recs.append(rec)
    df = pd.DataFrame(recs)
    df.to_csv(CSV, index=False)

    def pm(m, s):
        return f"{m:.4f} ± {s:.4f}" if pd.notna(s) else f"{m:.4f} (1 split)"

    L = ["# Every representation at MolE's configuration, over five scaffold splits\n",
         f"Configuration held fixed throughout: **{CFG['n_estimators']} trees, "
         f"max_depth {CFG['max_depth']}, eta {CFG['eta']}**, `subsample` and "
         "`colsample_bytree` at 1.0, `tree_method = exact` on CPU. This is MolE's published "
         "winner and it is the same for every row, so the only thing that differs between "
         "rows is the features.\n",
         "The five splits are MolE's own committed split plus four fresh scaffold splits of "
         "the same 957 / 120 / 120 shape, with no Bemis-Murcko scaffold in more than one "
         "part. Each fit is deterministic, so the ± is the spread of the split alone, with "
         "no training noise in it.\n",
         "| Method | Val. PR-AUC | Test PR-AUC | Test on MolE's own split |",
         "|---|---|---|---|"]
    for _, r in df.iterrows():
        orig = f"{r.test_original:.4f}" if pd.notna(r.get("test_original")) else "-"
        L.append(f"| {r.label} | {pm(r.valid_mean, r.get('valid_sd'))} | "
                 f"{pm(r.test_mean, r.get('test_sd'))} | {orig} |")
    L += [f"\nMolE published, for reference: validation {PUBLISHED[0]:.4f}, "
          f"test {PUBLISHED[1]:.4f}, which is the `Test on MolE's own split` column for "
          "the MolE row.\n",
          "Per-split test PR-AUC, in split order (`original`, then seeds 1 to 4):\n",
          "| Method | splits |", "|---|---|"]
    for _, r in df.iterrows():
        L.append(f"| {r.label} | {r.splits} |")
    L.append("\nOne caveat that applies to every row equally: the largest "
             "Bemis-Murcko scaffold family has 136 compounds, which cannot fit in "
             "a 120-compound test set, so it is in the training set of all five "
             "splits, MolE's own included. These numbers are performance on "
             "held-out scaffolds of ordinary size, not on the hardest ones.\n")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    print(f"wrote {OUT}\n")
    print("\n".join(L[3:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
