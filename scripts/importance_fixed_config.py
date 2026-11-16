"""Feature importances for the MolE + GPT rows under MolE's fixed configuration.

`run_fixed_config.py` saves per-pair predictions but not the fitted models, so importances
are not recoverable from its outputs. This script refits the same rows with the same fixed
configuration and dumps the importances.

The fits are deterministic (subsample = 1.0, colsample_bytree = 1.0), so each refit
reproduces the identical model. That is checked rather than assumed: every row's test
pooled PR-AUC is compared against the value `run_fixed_config.py` recorded in per_fit.csv,
and the run aborts on a mismatch above 1e-9.

Two questions are answered:

  1. Which features carry the gain. Reported per feature, and aggregated by block
     (strain one-hots / MolE dimensions / GPT descriptors). Block shares are reported
     alongside mean gain per feature, because the blocks differ greatly in width
     (1000 MolE dimensions against tens to hundreds of GPT ones) and a raw share simply
     rewards whichever block has more columns.

  2. Whether the important features agree across the six GPT models. The MolE dimensions
     are common to all six rows, so they can be compared directly (Spearman on gain, plus
     top-k overlap). The GPT vocabularies barely overlap between models, so for those the
     comparable quantity is how much importance the block takes, not which features.

Outputs, all under <out>/importance/:
    <slug>_importance.csv   per-feature gain, total_gain, weight, cover, share, block
    block_summary.csv       per row: share of total gain and mean gain per feature, by block
    mole_dim_agreement.csv  pairwise Spearman and top-k Jaccard on MolE dims across rows
    top_features.csv        the top 25 features of each row
    comparison.md           the written answer

Boosters are written to --model_dir (default: outside the repo) so a third refit is never
needed; each is a few hundred MB at depth 100, which is why they do not go in the repo.

Usage:
    python -I scripts/importance_fixed_config.py
    python -I scripts/importance_fixed_config.py --only "MolE + GPT-5.2"
    python -I scripts/importance_fixed_config.py --compare_only
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reproduce_mole_original import (MOLE_BEST, SF3, SPLIT_TSV, get_split,  # noqa: E402
                                     load_block, load_labels)
from run_fixed_config import SLUG, per_strain_ap, pooled_prauc  # noqa: E402

# Only the MolE + GPT rows. MolE alone is not refitted here; adding it later costs one
# 41-minute fit and would let the "do GPT features displace MolE's own dimensions"
# question be asked against a GPT-free reference.
ROWS = [
    ("MolE + GPT-4o-mini", "mole,gpt:gpt-4o-mini"),
    ("MolE + GPT-4.1-mini", "mole,gpt:gpt-4.1-mini"),
    ("MolE + GPT-4o", "mole,gpt:gpt-4o"),
    ("MolE + GPT-4.1", "mole,gpt:gpt-4.1"),
    ("MolE + GPT-5.1", "mole,gpt:gpt-5.1"),
    ("MolE + GPT-5.2", "mole,gpt:gpt-5.2"),
]
IMPORTANCE_TYPES = ("gain", "total_gain", "weight", "cover")
TOP_K = 20


def block_of(feature: str) -> str:
    if feature.startswith("strain_"):
        return "strain"
    if feature.startswith("mole_"):
        return "mole"
    if feature.startswith("gpt_"):
        return "gpt"
    return "chemdesc"


def importances(model: XGBClassifier, columns: list[str]) -> pd.DataFrame:
    """Per-feature importances, including features the model never split on (as 0)."""
    booster = model.get_booster()
    out = pd.DataFrame({"feature": columns})
    for kind in IMPORTANCE_TYPES:
        scores = booster.get_score(importance_type=kind)
        out[kind] = out["feature"].map(scores).fillna(0.0)
    out["block"] = out["feature"].map(block_of)
    total = out["total_gain"].sum()
    out["share"] = out["total_gain"] / total if total > 0 else 0.0
    return out.sort_values("total_gain", ascending=False).reset_index(drop=True)


def run(args) -> None:
    imp_dir = os.path.join(args.output_dir, "importance")
    os.makedirs(imp_dir, exist_ok=True)
    os.makedirs(args.model_dir, exist_ok=True)

    reference = pd.read_csv(os.path.join(args.output_dir, "per_fit.csv"))
    reference = reference.drop_duplicates("row").set_index("row")

    labels = load_labels(SF3)
    split = pd.read_csv(SPLIT_TSV, sep="\t", index_col="prestwick_ID")["split"]

    wanted = ROWS
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        wanted = [(n, b) for n, b in wanted if n in keep or SLUG[n] in keep]

    for name, blocks in wanted:
        dest = os.path.join(imp_dir, f"{SLUG[name]}_importance.csv")
        if os.path.exists(dest):
            print(f"{name}: importances already present, skipping", flush=True)
            continue

        features = pd.concat([load_block(b) for b in blocks.split(",")], axis=1, join="outer")
        data = get_split(features, labels, split)
        X_tr, y_tr, _ = data["train"]

        model = XGBClassifier(**MOLE_BEST, tree_method=args.tree_method, base_score=0.5,
                              device=args.device, random_state=0, n_jobs=args.nthread)
        started = time.time()
        model.fit(X_tr, y_tr)
        minutes = (time.time() - started) / 60

        # Determinism check against the original run.
        X_te, y_te, meta = data["test"]
        p = model.predict_proba(X_te)[:, 1]
        got = pooled_prauc(y_te, p)
        expected = float(reference.loc[name, "test_pooled"])
        delta = abs(got - expected)
        if delta > 1e-9:
            raise SystemExit(
                f"{name}: refit does not reproduce the original fit "
                f"(test pooled {got:.12f} vs {expected:.12f}, delta {delta:.2e}). "
                "The importances would not describe the model that produced the reported "
                "result, so nothing was written.")

        imp = importances(model, list(X_tr.columns))
        imp.insert(0, "row", name)
        imp.to_csv(dest, index=False)
        model.get_booster().save_model(os.path.join(args.model_dir, f"{SLUG[name]}.ubj"))

        top = imp.head(5)[["feature", "share"]].to_string(index=False)
        print(f"{name}: {minutes:.1f} min, reproduced to {delta:.1e}, "
              f"{int((imp['total_gain'] > 0).sum())}/{len(imp)} features used\n{top}\n",
              flush=True)


def compare(args) -> None:
    imp_dir = os.path.join(args.output_dir, "importance")
    frames = {}
    for name, _ in ROWS:
        path = os.path.join(imp_dir, f"{SLUG[name]}_importance.csv")
        if os.path.exists(path):
            frames[name] = pd.read_csv(path)
    if not frames:
        raise SystemExit("no importance files found; run without --compare_only first")
    print(f"comparing {len(frames)} rows: {', '.join(frames)}")

    fits = pd.read_csv(os.path.join(args.output_dir, "per_fit.csv")).drop_duplicates("row")
    fits = fits.set_index("row")

    # Block summary: share of total gain, and mean gain per feature to correct for width.
    recs = []
    for name, imp in frames.items():
        total = imp["total_gain"].sum()
        for block, g in imp.groupby("block"):
            recs.append({
                "row": name,
                "block": block,
                "n_features": len(g),
                "n_used": int((g["total_gain"] > 0).sum()),
                "share_of_gain": g["total_gain"].sum() / total,
                "mean_gain_per_feature": g["total_gain"].sum() / len(g),
                "share_per_feature": (g["total_gain"].sum() / total) / len(g),
            })
    blocks = pd.DataFrame(recs)
    blocks.to_csv(os.path.join(imp_dir, "block_summary.csv"), index=False)

    # Agreement on the MolE dimensions, which every row shares.
    mole = {}
    for name, imp in frames.items():
        g = imp[imp["block"] == "mole"].set_index("feature")["total_gain"]
        mole[name] = g
    mole = pd.DataFrame(mole).fillna(0.0)

    names = list(frames)
    recs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rho = spearmanr(mole[a], mole[b]).statistic
            top_a = set(mole[a].nlargest(TOP_K).index)
            top_b = set(mole[b].nlargest(TOP_K).index)
            inter = len(top_a & top_b)
            recs.append({"row_a": a, "row_b": b, "spearman_all_mole_dims": rho,
                         f"top{TOP_K}_shared": inter,
                         f"top{TOP_K}_jaccard": inter / len(top_a | top_b)})
    agree = pd.DataFrame(recs)
    agree.to_csv(os.path.join(imp_dir, "mole_dim_agreement.csv"), index=False)

    # How often each MolE dimension reaches a row's top 20.
    counts = pd.Series(0, index=mole.index, dtype=int)
    for name in names:
        counts[list(mole[name].nlargest(TOP_K).index)] += 1
    recurrence = counts.value_counts().sort_index(ascending=False)

    top_features = pd.concat([imp.head(25) for imp in frames.values()], ignore_index=True)
    top_features.to_csv(os.path.join(imp_dir, "top_features.csv"), index=False)

    # Written answer.
    L = []
    L.append("# Which features carry the gain, and do the models agree\n")
    L.append("Importances from refits of the MolE + GPT rows under MolE's fixed configuration")
    L.append("(n_estimators = 1000, max_depth = 100, eta = 0.1, subsample = 1.0, exact trees).")
    L.append("Every refit reproduced the original fit's test PR-AUC to within 1e-9, so these")
    L.append("importances describe the models that produced the reported numbers.\n")
    L.append("`total_gain` is the sum of loss reduction over every split on a feature; `share`")
    L.append("is a feature's fraction of the model's total gain.\n")

    L.append("## Where the gain goes, by block\n")
    L.append("| Row | Test per-strain | strain share | MolE share | GPT share | "
             "GPT features | GPT used | GPT share per feature | MolE share per feature |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for name in names:
        b = blocks[blocks["row"] == name].set_index("block")
        gpt = b.loc["gpt"] if "gpt" in b.index else None
        ml = b.loc["mole"]
        st = b.loc["strain"] if "strain" in b.index else None
        L.append("| {} | {:.4f} | {} | {:.1%} | {} | {} | {} | {} | {:.3%} |".format(
            name,
            fits.loc[name, "test_per_strain"],
            "{:.1%}".format(st["share_of_gain"]) if st is not None else "-",
            ml["share_of_gain"],
            "{:.1%}".format(gpt["share_of_gain"]) if gpt is not None else "-",
            int(gpt["n_features"]) if gpt is not None else "-",
            int(gpt["n_used"]) if gpt is not None else "-",
            "{:.3%}".format(gpt["share_per_feature"]) if gpt is not None else "-",
            ml["share_per_feature"]))
    L.append("")
    L.append("`share per feature` divides a block's share of gain by the number of features in")
    L.append("it, so the blocks can be compared without the wider block winning automatically.\n")

    L.append("## Do the six models rely on the same MolE dimensions?\n")
    L.append("All six rows contain the same 1,000 MolE dimensions, so this is a direct")
    L.append("comparison. Spearman is over every MolE dimension's total gain; the overlap is")
    L.append(f"on each row's top {TOP_K}.\n")
    L.append(f"| Row A | Row B | Spearman | Top-{TOP_K} shared | Jaccard |")
    L.append("|---|---|---|---|---|")
    for _, r in agree.iterrows():
        L.append("| {} | {} | {:.3f} | {}/{} | {:.3f} |".format(
            r["row_a"], r["row_b"], r["spearman_all_mole_dims"],
            int(r[f"top{TOP_K}_shared"]), TOP_K, r[f"top{TOP_K}_jaccard"]))
    L.append("")
    L.append(f"Spearman range {agree['spearman_all_mole_dims'].min():.3f} to "
             f"{agree['spearman_all_mole_dims'].max():.3f} "
             f"(median {agree['spearman_all_mole_dims'].median():.3f}); "
             f"top-{TOP_K} Jaccard {agree[f'top{TOP_K}_jaccard'].min():.3f} to "
             f"{agree[f'top{TOP_K}_jaccard'].max():.3f} "
             f"(median {agree[f'top{TOP_K}_jaccard'].median():.3f}).\n")
    L.append(f"How many of the six rows a MolE dimension reaches the top {TOP_K} of:\n")
    L.append("| Rows | MolE dimensions |")
    L.append("|---|---|")
    for k, v in recurrence.items():
        if k > 0:
            L.append(f"| {k} of {len(names)} | {v} |")
    L.append("")

    L.append("## Top features per row\n")
    for name in names:
        imp = frames[name]
        L.append(f"**{name}** (test per-strain {fits.loc[name, 'test_per_strain']:.4f})\n")
        L.append("| Feature | Block | Share | total_gain | splits |")
        L.append("|---|---|---|---|---|")
        for _, r in imp.head(10).iterrows():
            L.append("| `{}` | {} | {:.2%} | {:.1f} | {:.0f} |".format(
                r["feature"], r["block"], r["share"], r["total_gain"], r["weight"]))
        gpt_top = imp[imp["block"] == "gpt"].head(5)
        if len(gpt_top):
            L.append("")
            L.append("Highest-gain GPT descriptors: " + ", ".join(
                "`{}` ({:.2%})".format(r["feature"], r["share"])
                for _, r in gpt_top.iterrows()))
        L.append("")

    L.append("## Caveats\n")
    L.append("1. **Gain is unstable for correlated features.** The MolE dimensions are a learned")
    L.append("   embedding and are correlated with each other, so gain spread between two")
    L.append("   near-duplicate dimensions is arbitrary. Rankings of individual dimensions should")
    L.append("   be read as indicative; block-level shares are far more robust.")
    L.append("2. **One deterministic fit per row, so no error bars on any importance.**")
    L.append("3. **GPT vocabularies barely overlap across models** (maximum pairwise Jaccard")
    L.append("   0.119 exact, from the earlier overlap analysis), so the GPT blocks cannot be")
    L.append("   compared feature by feature across rows. Only the block's share is comparable.")
    L.append("4. **MolE alone was not refitted**, so this cannot say whether adding GPT features")
    L.append("   displaces MolE dimensions that a GPT-free model would have used. That needs one")
    L.append("   further 41-minute fit.")
    L.append("")

    path = os.path.join(imp_dir, "comparison.md")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print("\n".join(L[:40]))
    print(f"\nwrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output_dir", default="results_fixed_config")
    ap.add_argument("--model_dir",
                    default=os.path.join(os.path.expanduser("~"), "mole_fixed_config_models"),
                    help="where to save boosters; kept out of the repo (large files)")
    ap.add_argument("--tree_method", default="exact", choices=["exact", "hist"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--nthread", type=int, default=0)
    ap.add_argument("--only", default="", help="comma-separated row names or slugs")
    ap.add_argument("--compare_only", action="store_true",
                    help="rebuild the comparison from importance files already written")
    args = ap.parse_args()

    if args.tree_method == "exact" and args.device.startswith("cuda"):
        ap.error("tree_method=exact is CPU-only; xgboost silently needs hist on cuda")

    if not args.compare_only:
        run(args)
    compare(args)


if __name__ == "__main__":
    main()
