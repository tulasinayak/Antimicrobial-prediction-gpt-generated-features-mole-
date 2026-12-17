"""Where does the model's gain come from, and does a higher PR-AUC mean GPT helped?

Under MolE's published configuration, MolE + GPT-4o-mini scores 0.7808 against MolE's
0.7802 and so reads as "best". A paired bootstrap on the 120 test compounds puts that
difference at p = 0.92, and the feature importances say why: GPT-4o-mini's 38 columns take
1.35% of the model's total gain. That model is MolE with a rounding error attached, and it
looks best because it changed the model least.

So ranking the GPT feature sets by test PR-AUC ranks them by how little they did. This
script ranks them instead by how much the fitted model actually leaned on the GPT block,
primarily by how many GPT features reach the top 10 features overall, and reports the test
score alongside rather than as the criterion.

MolE alone and RDKit alone are baselines and are excluded from the ranking; they appear in
the figures as reference lines.

Outputs, each a separate figure so none of them is cramped:

  fig1_gain_share.(png|pdf)     gain share by feature block, per representation
  fig2_gain_vs_score.(png|pdf)  GPT gain share against test PR-AUC
  fig3_top_features.(png|pdf)   top-k features of the best-ranked representation
  attribution_ranking.csv       the re-ranked table
  attribution_stats.csv         every statistic behind it

Inputs:
  results_fixed_config/importance/*_importance.csv   (scripts/importance_fixed_config.py)
  results_fixed_config/table_fixed_config.csv        (scripts/run_fixed_config.py)

Rows whose importance file is missing are skipped with a note, so this can be run while
refits are still going and again when they finish.

    python scripts/plot_feature_attribution.py
    python scripts/plot_feature_attribution.py --top_k 25 --out_dir figures/attribution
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
BLOCK_LABEL = {"mole": "MolE embedding (1000 dims)", "strain": "strain indicators (40)",
               "gpt": "GPT features", "chemdesc": "RDKit descriptors"}
SHORT = {"MolE + GPT-4o-mini": "GPT-4o-mini", "MolE + GPT-4.1-mini": "GPT-4.1-mini",
         "MolE + GPT-4o": "GPT-4o", "MolE + GPT-4.1": "GPT-4.1",
         "MolE + GPT-5.1": "GPT-5.1", "MolE + GPT-5.2": "GPT-5.2",
         "MolE + RDKit": "MolE + RDKit", "MolE": "MolE alone",
         "RDKit descriptors": "RDKit alone"}
BASELINES = ("MolE", "RDKit descriptors")


def load(imp_dir: str, table: str):
    scores = pd.read_csv(table).set_index("row")
    frames = {}
    for path in sorted(glob.glob(os.path.join(imp_dir, "*_importance.csv"))):
        d = pd.read_csv(path)
        row = d["row"].iloc[0]
        if "block" not in d:
            d["block"] = d.feature.str.extract(r"^(mole|strain|gpt)_")[0].fillna("chemdesc")
        d["share"] = d.total_gain / d.total_gain.sum()
        d = d.sort_values("total_gain", ascending=False).reset_index(drop=True)
        d["rank"] = np.arange(1, len(d) + 1)
        frames[row] = d
    return frames, scores


def stats(frames, scores) -> pd.DataFrame:
    out = []
    for row, d in frames.items():
        gpt = d[d.block == "gpt"]
        out.append({
            "row": row, "short": SHORT.get(row, row),
            "test_pooled": scores.loc[row, "test_pooled"],
            "val_pooled": scores.loc[row, "val_pooled"],
            "n_gpt_features": int(len(gpt)),
            "gpt_in_top10": int((gpt["rank"] <= 10).sum()),
            "gpt_in_top20": int((gpt["rank"] <= 20).sum()),
            "gpt_in_top50": int((gpt["rank"] <= 50).sum()),
            "gpt_gain_share_pct": float(gpt.share.sum() * 100),
            "mole_gain_share_pct": float(d[d.block == "mole"].share.sum() * 100),
            "strain_gain_share_pct": float(d[d.block == "strain"].share.sum() * 100),
            "best_gpt_rank": int(gpt["rank"].min()) if len(gpt) else np.nan,
            "best_gpt_feature": gpt.feature.iloc[0] if len(gpt) else "",
            "best_gpt_pct_of_total": float(gpt.share.iloc[0] * 100) if len(gpt) else np.nan,
            "n_gpt_used": int((gpt.total_gain > 0).sum()),
            "gpt_used_fraction": float((gpt.total_gain > 0).mean()) if len(gpt) else np.nan,
        })
    return pd.DataFrame(out)


def ranked(s: pd.DataFrame) -> pd.DataFrame:
    """Rank by GPT presence in the top 10, then by GPT gain share. Baselines excluded."""
    r = s[~s.row.isin(BASELINES)].copy()
    r = r.sort_values(["gpt_in_top10", "gpt_gain_share_pct", "test_pooled"],
                      ascending=[False, False, False]).reset_index(drop=True)
    r.insert(0, "rank_by_gpt_use", np.arange(1, len(r) + 1))
    r["rank_by_test"] = r.test_pooled.rank(ascending=False).astype(int)
    return r


def fig_gain_share(frames, s, out_dir):
    order = s.sort_values("gpt_gain_share_pct")
    fig, ax = plt.subplots(figsize=(9.5, 0.62 * len(order) + 2.1), constrained_layout=True)
    y = np.arange(len(order))
    left = np.zeros(len(order))
    for block in ("mole", "strain", "gpt", "chemdesc"):
        vals = np.array([frames[r][frames[r].block == block].share.sum() * 100
                         for r in order.row])
        if vals.sum() == 0:
            continue
        ax.barh(y, vals, left=left, color=BLOCK_COLOUR[block],
                label=BLOCK_LABEL[block], height=0.68)
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels(order["short"], fontsize=10)
    for i, r in enumerate(order.itertuples()):
        ax.text(99.3, i, f"GPT {r.gpt_gain_share_pct:.2f}%  ", ha="right", va="center",
                fontsize=8.5, color="white", fontweight="bold")
        ax.text(101, i, f"test {r.test_pooled:.4f}", ha="left", va="center", fontsize=8.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of total XGBoost gain (%)")
    ax.set_title("MolE's embedding carries the model in every representation\n"
                 "The GPT block never exceeds a few percent of the gain", fontsize=11.5,
                 loc="left")
    ax.legend(fontsize=8.5, frameon=False, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.16))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    stem = os.path.join(out_dir, "fig1_gain_share")
    fig.savefig(stem + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(stem + ".pdf", bbox_inches="tight")
    plt.close(fig)
    return stem


def fig_gain_vs_score(s, out_dir, scores):
    g = s[~s.row.isin(BASELINES)].sort_values("gpt_gain_share_pct").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.6, 5.4), constrained_layout=True)
    # Baselines come from the score table, which has them even though they have no GPT
    # block and so no importance file.
    for name, colour, style in [("MolE", "#3b6ea5", "--"),
                                ("RDKit descriptors", "#6a9955", ":")]:
        if name in scores.index:
            v = float(scores.loc[name, "test_pooled"])
            ax.axhline(v, color=colour, lw=1.4, ls=style, zorder=1)
            ax.text(0.985, v, f"{SHORT[name]} = {v:.4f} ",
                    transform=ax.get_yaxis_transform(),
                    va="bottom", ha="right", fontsize=9, color=colour)
    ax.scatter(g.gpt_gain_share_pct, g.test_pooled, s=130, c=[BLOCK_COLOUR["gpt"]],
               zorder=3, edgecolor="white", linewidth=1.3)
    # Points cluster at the low end, so alternate the label side to stop them colliding.
    for i, r in enumerate(g.itertuples()):
        dx, ha = (11, "left") if i % 2 == 0 else (-11, "right")
        ax.annotate(f"{r.short}\n{r.gpt_in_top10} in top 10",
                    (r.gpt_gain_share_pct, r.test_pooled), textcoords="offset points",
                    xytext=(dx, 0), fontsize=9, va="center", ha=ha)
    ax.margins(x=0.22)
    if len(g) >= 3:
        from scipy import stats as st
        rho = st.spearmanr(g.gpt_gain_share_pct, g.test_pooled)
        sub = f"Spearman {rho.statistic:+.2f}, p = {rho.pvalue:.2f}"
    else:
        sub = f"{len(g)} representations so far"
    ax.set_xlabel("GPT share of total gain (%)")
    ax.set_ylabel("test PR-AUC (pooled)")
    ax.set_title("Leaning harder on GPT features does not raise the score\n" + sub,
                 fontsize=11.5, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    stem = os.path.join(out_dir, "fig2_gain_vs_score")
    fig.savefig(stem + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(stem + ".pdf", bbox_inches="tight")
    plt.close(fig)
    return stem


def fig_top_features(frames, r, top_k, out_dir):
    pick = r.iloc[0]
    d = frames[pick.row].head(top_k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 0.33 * top_k + 2.0), constrained_layout=True)
    ax.barh(np.arange(len(d)), d.share * 100,
            color=[BLOCK_COLOUR[b] for b in d.block], height=0.74)
    ax.set_yticks(np.arange(len(d)))
    ax.set_yticklabels(d.feature, fontsize=8.5)
    for t, b in zip(ax.get_yticklabels(), d.block):
        if b == "gpt":
            t.set_color(BLOCK_COLOUR["gpt"])
            t.set_fontweight("bold")
    for i, (sh, b) in enumerate(zip(d.share * 100, d.block)):
        ax.text(sh + 0.08, i, f"{sh:.2f}%", va="center", fontsize=7.5,
                color=BLOCK_COLOUR[b])
    ax.set_xlabel("share of total gain (%)")
    ax.set_title(f"{pick.short}: the {top_k} features the model leans on most\n"
                 f"{pick.gpt_in_top10} GPT feature(s) in the top 10, best is "
                 f"{pick.best_gpt_feature} at rank {int(pick.best_gpt_rank)}",
                 fontsize=11.5, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLOCK_COLOUR[b])
               for b in ("mole", "gpt", "strain")]
    ax.legend(handles, [BLOCK_LABEL[b] for b in ("mole", "gpt", "strain")],
              fontsize=8.5, loc="lower right", frameon=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    stem = os.path.join(out_dir, "fig3_top_features")
    fig.savefig(stem + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(stem + ".pdf", bbox_inches="tight")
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
    print(f"loaded {len(frames)}: {sorted(frames)}")
    if missing:
        print(f"MISSING, figures and ranking are partial: {missing}")

    os.makedirs(args.out_dir, exist_ok=True)
    s = stats(frames, scores)
    r = ranked(s)
    s.to_csv(os.path.join(args.out_dir, "attribution_stats.csv"), index=False)
    r.to_csv(os.path.join(args.out_dir, "attribution_ranking.csv"), index=False)

    print("\nRe-ranked by how much the model actually uses the GPT features")
    print("(MolE alone and RDKit alone excluded: they are the baselines)\n")
    cols = {"rank_by_gpt_use": "rank", "short": "representation",
            "gpt_in_top10": "top10", "gpt_in_top20": "top20",
            "gpt_gain_share_pct": "GPT gain %", "best_gpt_rank": "best rank",
            "best_gpt_feature": "best GPT feature", "n_gpt_features": "n GPT",
            "test_pooled": "test", "rank_by_test": "rank by test"}
    print(r[list(cols)].rename(columns=cols).round(3).to_string(index=False))
    for name in BASELINES:
        if name in s.row.values:
            b = s[s.row == name].iloc[0]
            print(f"  baseline {SHORT[name]:14} test {b.test_pooled:.4f}")

    for stem in (fig_gain_share(frames, s, args.out_dir),
                 fig_gain_vs_score(s, args.out_dir, scores),
                 fig_top_features(frames, r, args.top_k, args.out_dir)):
        print(f"wrote {stem}.png / .pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
