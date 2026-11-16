"""Boilerplate every Kaggle notebook in kaggle/0*/ needs, so the notebooks stay short.

A notebook uses it like this, before the bundle has been copied anywhere:

    import glob, os, sys
    sys.path[:0] = [os.path.dirname(h) for h in
                    glob.glob("/kaggle/input/**/kaggle_setup.py", recursive=True)]
    import kaggle_setup
    WORK = kaggle_setup.prepare(needs_rows=["mole_plus_gpt-4o"])   # or needs_rows=None

`prepare` locates the attached bundle, copies it to a writable folder, changes into it,
restores the .gz filenames Kaggle unpacks, checks every input is present, optionally
restores results from a previous version's output, and returns the working directory.
"""

from __future__ import annotations

import glob
import gzip
import importlib
import importlib.util
import os
import shutil
import subprocess
import sys


def assert_gpu() -> None:
    """Fail loudly if XGBoost would silently fall back to CPU."""
    import warnings

    import numpy as np
    import xgboost as xgb

    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"],
                         capture_output=True, text=True).stdout)
    print("xgboost", xgb.__version__)
    assert int(xgb.__version__.split(".")[0]) >= 2, "device='cuda' needs xgboost >= 2"
    X = np.random.rand(2000, 20)
    y = (X[:, 0] > 0.5).astype(int)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        xgb.train({"tree_method": "hist", "device": "cuda", "objective": "binary:logistic"},
                  xgb.DMatrix(X, label=y), 10)
    fell_back = [str(w.message) for w in caught if "GPU" in str(w.message)]
    assert not fell_back, ("XGBoost fell back to CPU. Set Accelerator = GPU in the "
                           f"notebook settings.\n{fell_back}")
    print("GPU training confirmed")


def report_cpu() -> None:
    """For the exact-tree notebooks, which must run on CPU."""
    import xgboost as xgb
    print("xgboost", xgb.__version__, "| cores", os.cpu_count())
    print("tree_method=exact is CPU-only in XGBoost, so these notebooks need no accelerator.")


def install_missing() -> None:
    """build_train.py imports rdkit; the SF3 workbook needs openpyxl."""
    for module, package in [("rdkit", "rdkit"), ("openpyxl", "openpyxl")]:
        if importlib.util.find_spec(module) is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", package], check=True)
    import pandas, sklearn
    print("pandas", pandas.__version__, "| scikit-learn", sklearn.__version__)


def _knows_rows(bundle: str, rows: list[str]) -> bool:
    path = os.path.join(bundle, "scripts/run_mole_protocol_search.py")
    if not os.path.exists(path):
        return False
    src = open(path, encoding="utf-8").read()
    return all(f'"{r}"' in src for r in rows)


def prepare(needs_rows: list[str] | None = None, restore: str | None = None,
            work: str = "/kaggle/working/gpt_mole") -> str:
    """Copy the attached bundle somewhere writable and return that directory."""
    found = [os.path.dirname(os.path.dirname(h))
             for h in glob.glob("/kaggle/input/**/notebooks/build_train.py", recursive=True)]
    assert found, ("Bundle not found. Attach the dataset built from kaggle/gpt_mole_bundle.zip "
                   "in the Input panel.")
    usable = [b for b in found if needs_rows is None or _knows_rows(b, needs_rows)]
    if not usable:
        listing = "\n".join(f"  {b}" for b in found)
        raise AssertionError(
            "The attached dataset is an older version: its scripts/run_mole_protocol_search.py "
            "does not define all of " + ", ".join(needs_rows or []) + ".\n"
            "Attached bundle(s):\n" + listing + "\n"
            "Fix: rebuild with `python -I kaggle/build_bundle.py`, upload the zip to the dataset "
            "as a New Version, then remove and re-add the dataset in this notebook's Input panel "
            "so the newest version is used.")
    bundle = usable[0]
    # dirs_exist_ok refreshes code and data in place while keeping anything already
    # computed under results/, so a newer dataset version takes effect without a restart.
    shutil.copytree(bundle, work, dirs_exist_ok=True)
    os.chdir(work)
    print("bundle:", bundle, "-> working in", os.getcwd())
    if os.path.exists("MANIFEST.txt"):
        print(open("MANIFEST.txt").read())

    sys.path.insert(0, "scripts")
    import run_table1
    importlib.reload(run_table1)

    # Kaggle decompresses .gz files inside an uploaded dataset, so x.tsv.gz arrives as
    # x.tsv. Re-compress them under the names the scripts expect.
    needed = [run_table1.SF3, run_table1.SPLIT, run_table1.MOLE, run_table1.PRESTWICK,
              run_table1.CHEMDESC, *run_table1.FREEFORM.values()]
    for path in needed:
        if path.endswith(".gz") and not os.path.exists(path) and os.path.exists(path[:-3]):
            with open(path[:-3], "rb") as src, gzip.open(path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            print("re-compressed", path)
    missing = [p for p in needed if not os.path.exists(p)]
    assert not missing, f"Missing inputs: {missing}"
    print(f"all {len(needed)} inputs present")

    if restore:
        for d in glob.glob(f"/kaggle/input/**/{os.path.basename(restore)}", recursive=True):
            if d.startswith(bundle):
                continue
            shutil.copytree(d, restore, dirs_exist_ok=True)
            print("restored earlier results from", d)
    return work


def package(output_dir: str, name: str) -> str:
    """Zip a results folder into /kaggle/working so it appears under the Output tab."""
    archive = shutil.make_archive(f"/kaggle/working/{name}", "zip", output_dir)
    print(archive, f"{os.path.getsize(archive) / 1024 ** 2:.1f} MB")
    return archive
