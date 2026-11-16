"""Where does the model's gain actually come from, and does a higher PR-AUC mean GPT helped?

The point of the figure
-----------------------
Under MolE's published configuration, MolE + GPT-4o-mini scores 0.7808 against MolE's
0.7802 and so reads as "best" in the table. A paired bootstrap on the 120 test compounds
puts that difference at p = 0.92, and the feature importances say why: GPT-4o-mini's 38
columns take 1.35% of the model's total gain, so that model is MolE with a rounding error
attached. "Best" there means "changed the model least".

This script makes that visible, and then finds the opposite case: the representation where
GPT features carry real weight, including one inside the top ten features overall.

Panels
------
A  Gain share by feature block per representation, with test PR-AUC alongside. MolE's
   1000 dimensions dominate every row, so a higher score is not evidence that GPT helped.
B  GPT gain share against test PR-AUC. If GPT features were driving the score this would
   slope up. It does not.
C  The top 20 features of the representation with the strongest GPT presence, coloured by
   block, so the GPT features that do matter can be named.

Inputs
------
results_fixed_config/importance/*_importance.csv   (scripts/importance_fixed_config.py)
results_fixed_config/table_fixed_config.csv        (scripts/run_fixed_config.py)

Rows whose importance file is missing are skipped with a note, so this can be run while
the refits are still going and again when they finish.

Usage
-----
    python scripts/plot_feature_attribution.py
    python scripts/plot_feature_attribution.py --top_k 30 --out_dir figures/attribution
"""

from __future__ import annotations

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLOCK_COLOUR = {"mole": "#3b6ea5", "strain": "#b0b7c3",
                "gpt": "#d1603d", "chemdesc": "#6a9955"}
BLOCK_LABEL = {"mole": "MolE embedding (1000)", "strain": "strain indicators (40)",
               "gpt": "GPT features", "chemdesc": "RDKit descriptors"}
SHORT = {"MolE + GPT-4o-mini": "GPT-4o-mini", "MolE + GPT-4.1-mini": "GPT-4.1-mini",
         "MolE + GPT-4o": "GPT-4o", "MolE + GPT-4.1": "GPT-4.1",
         "MolE + GPT-5.1": "GPT-5.1", "MolE + GPT-5.2": "GPT-5.2",
         "MolE + RDKit": "RDKit added", "MolE": "MolE alone",
         "RDKit descriptors": "RDKit alone"}


def load(imp_dir: str, table: str) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    scores = pd.read_csv(table).set_index("row")
    frames = {}
    for path in sorted(glob.glob(os.path.join(imp_dir, "*_importance.csv"))):
        d = pd.read_csv(path)
        row = d["row"].iloc[0]
        if "block" not in d:
            d["block"] = (d.feature.str.extract(r"^(mole|strain|gpt)_")[0].fillna("chemdesc"))
        d["share"] = d.total_gain / d.total_gain.sum()
        d = d.sort_values("total_gain", ascending=False).reset_index(drop=True)
        d["rank"] = np.arange(1, len(d) + 1)
        frames[row] = d
    return frames, scores


def stats(frames: dict[str, pd.DataFrame], scores: pd.DataFrame) -> pd.DataFrame:
    out = []
    for row, d in frames.items():
        gpt = d[d.block == "gpt"]
        rec = {"row": row, "short": SHORT.get(row, row),
               "test_pooled": scores.loc[row, "test_pooled"],
               "n_features": int(scores.loc[row, "n_features"]),
               "n_gpt_features": int((d.block == "gpt").sum()),
               "gpt_gain_share_pct": float(gpt.share.sum() * 100),
               "mole_gain_share_pct": float(d[d.block == "mole"].share.sum() * 100),
               "strain_gain_share_pct": float(d[d.block == "strain"].share.sum() * 100),
               "best_gpt_rank": int(gpt["rank"].min()) if len(gpt) else np.nan,
               "best_gpt_feature": gpt.feature.iloc[0] if len(gpt) else "",
               "gpt_in_top10": int((gpt["rank"] <= 10).sum()),
               "gpt_in_top20": int((gpt["rank"] <= 20).sum()),
               "gpt_in_top50": int((gpt["rank"] <= 50).sum())}
        out.append(rec)
    return pd.DataFrame(out).sort_values("test_pooled", ascending=False)


def figure(frames, s: pd.DataFrame, top_k: int, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    fig = plt.figure(figsize=(13.5, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 0.95, 1.15])
    axA, axB, axC = (fig.add_subplot(gs[0, i]) for i in range(3))

    # ---- A: stacked gain share
    order = s.sort_values("test_pooled")
    ypos = np.arange(len(order))
    left = np.zeros(len(order))
    for block in ("mole", "strain", "gpt", "chemdesc"):
        vals = np.array([frames[r][frames[r].block == block].share.sum() * 100
                         for r in order.row])
        if vals.sum() == 0:
            continue
        axA.barh(ypos, vals, left=left, color=BLOCK_COLOUR[block],
                 label=BLOCK_LABEL[block], height=0.72)
        left += vals
    axA.set_yticks(ypos)
    axA.set_yticklabels([f"{r}   {t:.4f}" for r, t in zip(order["short"], order.test_pooled)],
                        fontsize=9)
    axA.set_xlabel("share of total XGBoost gain (%)")
    axA.set_xlim(0, 100)
    axA.set_title("A   MolE's features carry the model,\n      whatever the test score says",
                  loc="left", fontsize=10)
    axA.legend(fontsize=7.5, loc="lower right", frameon=False)
    for i, r in enumerate(order.itertuples()):
        axA.text(99, i, f"GPT {r.gpt_gain_share_pct:.1f}%", ha="right", va="center",
                 fontsize=7.5, color="white", fontweight="bold")
    axA.spines[["top", "right"]].set_visible(False)

    # ---- B: GPT gain share vs score
    axB.scatter(s.gpt_gain_share_pct, s.test_pooled, s=52,
                c=[BLOCK_COLOUR["gpt"]], zorder=3, edgecolor="white", linewidth=0.8)
    for r in s.itertuples():
        axB.annotate(r.short, (r.gpt_gain_share_pct, r.test_pooled),
                     textcoords="offset points", xytext=(6, 3), fontsize=7.5)
    mole = s[s.row == "MolE"]
    if len(mole):
        axB.axhline(float(mole.test_pooled.iloc[0]), color="#3b6ea5", lw=1,
                    ls="--", zorder=1)
        axB.text(axB.get_xlim()[1], float(mole.test_pooled.iloc[0]), " MolE alone",
                 va="bottom", ha="right", fontsize=7.5, color="#3b6ea5")
    if len(s) >= 3:
        from scipy import stats as st
        rho = st.spearmanr(s.gpt_gain_share_pct, s.test_pooled)
        axB.set_title(f"B   More GPT gain does not buy accuracy\n"
                      f"      Spearman {rho.statistic:+.2f}, p = {rho.pvalue:.2f}",
                      loc="left", fontsize=10)
    else:
        axB.set_title("B   More GPT gain does not buy accuracy", loc="left", fontsize=10)
    axB.set_xlabel("GPT share of total gain (%)")
    axB.set_ylabel("test PR-AUC (pooled)")
    axB.spines[["top", "right"]].set_visible(False)

    # ---- C: top features of the row with the most GPT presence
    pick = s.sort_values(["gpt_in_top10", "gpt_gain_share_pct"], ascending=False).iloc[0]
    d = frames[pick.row].head(top_k).iloc[::-1]
    axC.barh(np.arange(len(d)), d.share * 100,
             color=[BLOCK_COLOUR[b] for b in d.block], height=0.78)
    axC.set_yticks(np.arange(len(d)))
    axC.set_yticklabels(d.feature, fontsize=6.6)
    for t, b in zip(axC.get_yticklabels(), d.block):
        if b == "gpt":
            t.set_color(BLOCK_COLOUR["gpt"])
            t.set_fontweight("bold")
    axC.set_xlabel("share of total gain (%)")
    axC.set_title(f"C   {pick.short}: top {top_k} features\n"
                  f"      {pick.gpt_in_top10} GPT in the top 10 "
                  f"(best rank {int(pick.best_gpt_rank)})", loc="left", fontsize=10)
    axC.spines[["top", "right"]].set_visible(False)

    stem = os.path.join(out_dir, "feature_attribution")
    fig.savefig(stem + ".png", dpi=200)
    fig.savefig(stem + ".pdf")
    plt.close(fig)
    return stem


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--importance_dir", default="results_fixed_config/importance")
    ap.add_argument("--table", default="results_fixed_config/table_fixed_config.csv")
    ap.add_argument("--out_dir", default="figures/attribution")
    ap.add_argument("--top_k", type=int, default=20)
    args = ap.parse_args()

    frames, scores = load(args.importance_dir, args.table)
    if not frames:
        print(f"no *_importance.csv under {args.importance_dir}; run "
              "scripts/importance_fixed_config.py first")
        return 1
    expected = [r for r in scores.index if r.startswith("MolE + GPT")]
    missing = [r for r in expected if r not in frames]
    print(f"loaded {len(frames)} importance file(s): {sorted(frames)}")
    if missing:
        print(f"still missing (figure will be partial): {missing}")

    s = stats(frames, scores)
    os.makedirs(args.out_dir, exist_ok=True)
    s.to_csv(os.path.join(args.out_dir, "attribution_stats.csv"), index=False)
    cols = ["short", "test_pooled", "n_gpt_features", "gpt_gain_share_pct",
            "mole_gain_share_pct", "best_gpt_rank", "best_gpt_feature",
            "gpt_in_top10", "gpt_in_top20"]
    print()
    print(s[cols].round(3).to_string(index=False))

    stem = figure(frames, s, args.top_k, args.out_dir)
    print(f"\nwrote {stem}.png and {stem}.pdf")
    print(f"wrote {os.path.join(args.out_dir, 'attribution_stats.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
