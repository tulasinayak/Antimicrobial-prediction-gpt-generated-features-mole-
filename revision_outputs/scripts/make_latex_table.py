"""The nine-row table as LaTeX, for the draft and for Sebastian.

Numbers come straight from results/repeated_splits_*/splits.csv, never retyped, so the
table cannot drift from the runs. Three decimals by default, which is what the earlier
table he has already seen used; --digits 4 gives the finer version.

    python -I revision_outputs/scripts/make_latex_table.py
"""

from __future__ import annotations

import argparse
import glob
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LABEL = {"mole_only": "MolE", "mole_plus_rdkit": "MolE + RDKit",
         "rdkit_only": "RDKit descriptors"}


def label(row: str) -> str:
    if row in LABEL:
        return LABEL[row]
    return "MolE + GPT-" + row[len("mole_plus_gpt-"):]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--digits", type=int, default=3)
    ap.add_argument("--out", default="revision_outputs/table_for_sebastian.tex")
    args = ap.parse_args()
    d = args.digits

    frames = [pd.read_csv(f) for f in
              glob.glob(os.path.join(ROOT, "results", "repeated_splits_*", "splits.csv"))]
    df = pd.concat(frames, ignore_index=True)
    g = df.groupby("row").agg(valid_mean=("valid_prauc", "mean"),
                              valid_sd=("valid_prauc", lambda s: s.std(ddof=1)),
                              test_mean=("test_prauc", "mean"),
                              test_sd=("test_prauc", lambda s: s.std(ddof=1)),
                              n=("test_prauc", "size")).reset_index()
    assert (g.n == 5).all(), f"not every row has five splits: {g[['row', 'n']].to_dict('records')}"
    g = g.sort_values("test_mean", ascending=False)

    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Each representation at MolE's published XGBoost configuration "
         r"(1000 trees, \texttt{max\_depth} 100, \texttt{eta} 0.1, \texttt{subsample} 1.0), "
         r"evaluated on five scaffold splits: MolE's own split and four further splits of "
         r"the same 957/120/120 shape. Mean $\pm$ standard deviation over the five splits.}",
         r"\label{tab:common-config}", r"\begin{tabular}{lcc}", r"\toprule",
         r"Method & Val. PR-AUC & Test PR-AUC \\", r"\midrule"]
    for _, r in g.iterrows():
        L.append(f"{label(r.row)} & ${r.valid_mean:.{d}f} \\pm {r.valid_sd:.{d}f}$ "
                 f"& ${r.test_mean:.{d}f} \\pm {r.test_sd:.{d}f}$ \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    path = os.path.join(ROOT, args.out)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
