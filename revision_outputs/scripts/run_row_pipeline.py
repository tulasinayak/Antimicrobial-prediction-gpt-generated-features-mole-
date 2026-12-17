"""Run one representation end to end: fixed grid, then scaffold CV at its own winner.

The CV configuration is not known in advance; it is whatever the grid selects on
validation PR-AUC for that row. This driver runs the grid, reads the selection back out
of table_fixed_grid.csv, and starts the cross-validation with it, so the two stages can be
queued unattended.

Both stages resume, so re-running after an interruption picks up where it stopped.

    python -I revision_outputs/scripts/run_row_pipeline.py --row mole_plus_gpt-5.2
    python -I revision_outputs/scripts/run_row_pipeline.py --row rdkit_only --skip_grid
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def sh(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}\n", flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"failed ({r.returncode}): {' '.join(cmd)}")


# run_scaffold_cv.py uses its own shorter row names.
CV_NAME = {"mole_only": "mole", "rdkit_only": "rdkit", "mole_plus_rdkit": "mole_plus_rdkit"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", required=True)
    ap.add_argument("--skip_grid", action="store_true")
    ap.add_argument("--skip_cv", action="store_true")
    args = ap.parse_args()

    row = args.row
    grid_dir = f"results/fixed_grid_{row}"
    cv_dir = f"results/scaffold_cv_{row}"
    py = [sys.executable, "-I"]

    started = time.time()
    if not args.skip_grid:
        print(f"######## {row}: stage 1, 24-configuration grid", flush=True)
        sh(py + ["scripts/run_fixed_grid.py", "--rows", row,
                 "--tree_method", "exact", "--device", "cpu", "--output_dir", grid_dir])

    table = pd.read_csv(os.path.join(ROOT, grid_dir, "table_fixed_grid.csv"))
    sel = table.loc[table.row == row].iloc[0]
    depth, trees, eta = int(sel.best_depth), int(sel.best_trees), float(sel.best_eta)
    print(f"\n######## {row}: grid selected depth {depth} / {trees} trees / eta {eta:g}"
          f"  (valid {sel.valid:.4f}, test {sel.test:.4f})", flush=True)

    if not args.skip_cv:
        print(f"######## {row}: stage 2, scaffold 5-fold CV at that configuration",
              flush=True)
        sh(py + ["scripts/run_scaffold_cv.py", "--rows", CV_NAME.get(row, row),
                 "--n_estimators", str(trees), "--max_depth", str(depth),
                 "--eta", str(eta), "--subsample", "1.0",
                 "--tree_method", "exact", "--device", "cpu", "--output_dir", cv_dir])

    print(f"\n######## {row}: done in {(time.time() - started) / 3600:.1f} h", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
