# Table and surrounding-text revisions

This plan keeps the existing five-trial common-search comparison together: Table 1 reports pooled average precision (AP), and the appendix reports mean per-strain AP for the same five trials. The earlier nine-row pooled table from the fixed-configuration run is a different experiment; do not substitute it for this Table 1.

The common-search pooled validation AP values below were read from each trial's final selected-model validation output. Pooled test AP values come from the five-trial results summary. Both use `average_precision_score` over all compound--strain pairs. The released MolE implementation instead calculates the published PR-AUC with trapezoidal `auc(recall, precision)`, so its reported scores belong in the separate reference paragraph below, not as rows in the common-search table.

## Table 1: pooled AP under the common-search protocol

Replace the current Table 1 body and caption with:

```latex
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcc}
\toprule
Representation & Val. pooled AP & Test pooled AP \\
\midrule
MolE & 0.6778\PM0.0339 & 0.6734\PM0.0259 \\
RDKit descriptors & 0.6802\PM0.0082 & 0.6905\PM0.0069 \\
MolE + RDKit & 0.7034\PM0.0031 & 0.6809\PM0.0156 \\
MolE + GPT-4o & 0.6950\PM0.0093 & 0.6845\PM0.0075 \\
MolE + GPT-4o-mini & 0.6906\PM0.0160 & 0.6745\PM0.0298 \\
MolE + GPT-4.1 & 0.7093\PM0.0053 & 0.6892\PM0.0159 \\
MolE + GPT-4.1-mini & 0.7038\PM0.0066 & 0.6751\PM0.0136 \\
MolE + GPT-5.1 & \textbf{0.7210\PM0.0082} & 0.6439\PM0.0209 \\
MolE + GPT-5.2 & 0.6939\PM0.0043 & \textbf{0.7055\PM0.0171} \\
\bottomrule
\end{tabular}
\caption{Pooled average precision (AP) for the common-search protocol. For each split, AP is computed once over all 4,800 compound--strain pairs. Values are mean\PM{}std over five trials (seeds 0--4).}
\label{tab:main}
\end{table}
```

These pooled entries are common-search results, not the fixed published MolE configuration. The fixed-configuration pooled scores are reported separately below.

## Appendix table: mean per-strain AP

Replace the mean-per-strain results table in the appendix with:

```latex
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcc}
\toprule
Representation & Val. mean per-strain AP & Test mean per-strain AP \\
\midrule
\multicolumn{3}{l}{\textit{Common-search protocol: mean\PM{}std over five trials}} \\
MolE & 0.6885\PM0.0339 & 0.6818\PM0.0234 \\
RDKit descriptors & 0.6917\PM0.0068 & 0.6977\PM0.0083 \\
MolE + RDKit & 0.7126\PM0.0051 & 0.6861\PM0.0153 \\
MolE + GPT-4o & 0.7088\PM0.0104 & 0.6898\PM0.0075 \\
MolE + GPT-4o-mini & 0.6998\PM0.0164 & 0.6825\PM0.0251 \\
MolE + GPT-4.1 & 0.7183\PM0.0071 & 0.6962\PM0.0153 \\
MolE + GPT-4.1-mini & 0.7118\PM0.0062 & 0.6844\PM0.0126 \\
MolE + GPT-5.1 & \textbf{0.7311\PM0.0075} & 0.6594\PM0.0228 \\
MolE + GPT-5.2 & 0.7064\PM0.0069 & \textbf{0.7102\PM0.0164} \\
\midrule
\multicolumn{3}{l}{\textit{MolE reference evaluations}} \\
MolE (published test predictions) & -- & 0.7945 \\
MolE (published configuration reproduced) & 0.7072 & 0.7976 \\
\bottomrule
\end{tabular}
\caption{Mean per-strain average precision (AP), computed within each strain and averaged equally over the 40 strains. Common-search entries are mean\PM{}std over five trials (seeds 0--4). The published MolE test value (0.7945) was calculated from the released test predictions; per-strain validation predictions were unavailable. The reproduced fixed-configuration scores are single results, not five-trial summaries.}
\label{tab:perstrain}
\end{table}
```

Use `--` for the published MolE validation cell: the source provides no per-strain validation predictions from which to calculate that value. Do not substitute its pooled validation PR-AUC (0.7010) into this mean-per-strain column.

## Surrounding text edits

### Experimental Setup: define both metrics

In `Antimicrobial Prediction Task`, replace the current final sentence defining the primary metric with:

> We report pooled average precision (AP) across all compound--strain pairs and mean per-strain AP. Pooled AP is computed once over all pairs using `average_precision_score`; mean per-strain AP is computed separately for each strain and averaged equally over the 40 strains.

In `Baselines and Downstream Prediction`, keep the five-trial common-search description, but call the selection metric "mean validation per-strain AP" and state that Table~\ref{tab:main} reports pooled AP while Table~\ref{tab:perstrain} reports mean per-strain AP.

### MolE published-score reference paragraph

Replace the current paragraph that mixes the published values, reproduction values, and search results with:

> The original MolE study reports PR-AUC values of 0.7010 on validation and 0.7797 on test for its validation-selected configuration. Its released code computes the pooled score as the trapezoidal area under one precision--recall curve over compound--strain pairs. Reproducing that fixed configuration on our scaffold split gives pooled PR-AUCs of 0.7021 on validation and 0.7802 on test. These fixed-configuration results are a separate reproduction reference; Table~\ref{tab:main} reports the five-trial common-search results using average precision.

This wording does not claim that the paper itself uses the word "pooled." It distinguishes the paper's reported metric from the common-search AP table.

### Results paragraph

Replace the current paragraph following Table~\ref{tab:main} with:

> Table~\ref{tab:main} compares the representations using pooled AP under the common-search protocol. MolE+GPT-5.2 has the highest mean test pooled AP (0.7055\PM0.0171), followed by RDKit descriptors (0.6905\PM0.0069) and MolE+GPT-4.1 (0.6892\PM0.0159). MolE alone scores 0.6734\PM0.0259. The corresponding mean per-strain results are reported in Table~\ref{tab:perstrain}; MolE+GPT-5.2 is also highest there (0.7102\PM0.0164), compared with 0.6977\PM0.0083 for RDKit and 0.6818\PM0.0234 for MolE. The ordering is descriptive for this single scaffold split.

### Appendix C and old references

- Rename `Full Prediction Results and Hyperparameters` to `Mean per-Strain Results and Protocol Details`, and use `\label{app:perstrain}` if you refer to the section rather than the table.
- Put Table~\ref{tab:perstrain} in that section. Keep the common-protocol search and preprocessing details needed to reproduce the five-trial results.
- Remove the old table that puts pooled and per-strain values side by side; Table 1 and the new appendix table now report those metrics separately.
- If you are dropping the separate original-MolE-search-space experiment, remove its table and the Results claims about 0.7361, 0.7146, 0.7079, and the paired-test p-value. Remove or revise the Discussion sentence that says the original MolE search was run only for a subset of models. If you retain that experiment, keep it as a separately labeled pooled-results table and retain its methods and claims; do not merge it with Table~\ref{tab:main}.
- Replace references to `\ref{app:protocol}` with the new label where they refer to the per-strain table; delete references that referred only to the removed original-search table.

### Abstract and Conclusion

Update the abstract's "highest mean test PR-AUC" sentence to say that, under the common-search protocol, MolE+GPT-5.2 has the highest pooled test AP (0.7055\PM0.0171) and the highest mean per-strain test AP (0.7102\PM0.0164). Keep the discussion of the fixed-configuration reproduction separate from these five-trial results.

In the Conclusion, use the same distinction: the common-search comparison favors MolE+GPT-5.2 on both reported AP summaries, while the separate fixed-configuration reproduction closely matches the published MolE pooled PR-AUC. Avoid suggesting these are the same hyperparameter protocol or the same PR-curve integration formula.

## Metric and protocol distinctions to preserve

- Table 1 and the common-search appendix rows use `average_precision_score` (AP).
- The original MolE code's published pooled score uses trapezoidal `auc(recall, precision)`.
- The 0.7945 published MolE mean-per-strain test score is recomputed from the released test predictions; it is not a per-strain score printed in the paper.
- The 0.7072/0.7976 reproduced MolE mean-per-strain scores are one fixed-configuration evaluation, not a five-trial mean or standard deviation.
- Do not mix values from the fixed-configuration all-model run into Table 1's common-search rows.

