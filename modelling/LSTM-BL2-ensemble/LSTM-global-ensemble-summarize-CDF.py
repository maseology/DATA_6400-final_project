import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---- helper: station KGE -> empirical CDF (KGE >= 0) ----
def make_cdf(df, kge_col):
    kge = df.rename(columns={kge_col: "KGE"})

    excluded = (kge["KGE"] < 0).sum()

    cdf_df = (
        kge.loc[kge["KGE"] >= 0, ["KGE"]]
        .sort_values("KGE")
        .reset_index(drop=True)
    )
    cdf_df["cdf"] = (cdf_df.index + 1) / len(cdf_df)

    return {
        "cdf": cdf_df,
        "excluded": excluded,
        "median": cdf_df["KGE"].median()
    }


# ---- read data ----
gr4j = pd.read_csv("dat/summarizeGR4J.csv")
lstm = pd.read_csv("lstm-global-concat-ensemble-mean_kge_all_basins.csv")
locSW = pd.read_csv("dat/locSW.csv")
dftest = pd.read_csv("dat/06getTestBasins-test_gauges.csv") # 03-getTestBasins-test_gauges.csv")

# find all ensemble history files
history_files = sorted(glob.glob("lstm-global-concat_training_history_*.csv"))

# ---- clean names ----
locSW["LOC_NAME"] = locSW["LOC_NAME"].str.replace(" ", "-", regex=False)
locSW["LOC_NAME"] = locSW["LOC_NAME"].str.replace("'", "", regex=False)

dftest["LOC_NAME"] = dftest["LOC_NAME"].str.replace(" ", "_", regex=False)
dftest["LOC_NAME"] = dftest["LOC_NAME"].str.replace("'", "", regex=False)

lstm = lstm.merge(locSW[["LOC_ID", "LOC_NAME"]], on="LOC_ID", how="inner")
lstm["LOC_NAME"] = lstm["LOC_NAME"].str.replace(" ", "-", regex=False)
lstm["LOC_NAME"] = lstm["LOC_NAME"].str.replace("'", "", regex=False)


# =================================================
# Plot 1: CDF of station-max KGE
# =================================================
gr4j_out = make_cdf(gr4j, kge_col="DIAG_KLING_GUPTA")
lstm_out = make_cdf(lstm, kge_col="KGE")

gr4j_cdf = gr4j_out["cdf"].copy()
gr4j_cdf["model"] = "Baseline 1: GR4J"

lstm_cdf = lstm_out["cdf"].copy()
lstm_cdf["model"] = "Baseline 2: LSTM"

cdf_all = pd.concat([gr4j_cdf, lstm_cdf], ignore_index=True)


# =================================================
# Plot 2: Relative performance vs GR4J baseline
# =================================================
gr4j_merge = (
    gr4j.rename(columns={"DIAG_KLING_GUPTA": "KGE_GR4J"})
    .merge(dftest, left_on="station", right_on="LOC_NAME_norm", how="inner")
)

lstm_2 = lstm.copy()
lstm_2["KGE_LSTM"] = lstm_2["KGE"]

kge_all = gr4j_merge.merge(lstm_2, on="LOC_ID", how="inner")

kge_all = kge_all[
    kge_all["KGE_GR4J"].notna() &
    kge_all["KGE_LSTM"].notna()
].copy()

kge_all_pos = kge_all[
    (kge_all["KGE_GR4J"] > 0) &
    (kge_all["KGE_LSTM"] > 0)
].copy()

kge_all_pos["baseline_bin"] = pd.cut(
    kge_all_pos["KGE_GR4J"],
    bins=[-float("inf"), 0.6, 0.75, float("inf")],
    labels=["< 0.6", "0.6 to 0.75", "> 0.75"],
    right=True
)

kge_ratio = kge_all_pos[["LOC_ID", "baseline_bin", "KGE_GR4J", "KGE_LSTM"]].copy()
kge_ratio["ratio_to_baseline"] = kge_ratio["KGE_LSTM"] / kge_ratio["KGE_GR4J"]

bin_counts = (
    kge_all_pos.groupby("baseline_bin", observed=False)
    .size()
    .reset_index(name="n")
)
bin_counts["label"] = "n = " + bin_counts["n"].astype(str)


# =================================================
# Plot 3: Training history line plot
# =================================================
dfs = []
for i, f in enumerate(history_files):
    h = pd.read_csv(f)

    # ensure epoch exists
    if "epoch" not in h.columns:
        h["epoch"] = range(1, len(h) + 1)

    if h["epoch"].min() == 0:
        h["epoch"] = h["epoch"] + 1

    h["ensemble"] = i  # track member
    dfs.append(h)

history_all = pd.concat(dfs, ignore_index=True)


# =================================================
# Combined figure: 3 panels
# =================================================
fig = plt.figure(figsize=(21, 6))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.4, 1.0], wspace=0.35)

# -------- panel 1: CDF --------
ax1 = fig.add_subplot(gs[0, 0])

ax1.axvline(gr4j_out["median"], linestyle=":", linewidth=1)
ax1.axvline(lstm_out["median"], linestyle="--", linewidth=1)

for model, group in cdf_all.groupby("model"):
    ax1.plot(group["KGE"], group["cdf"], linewidth=1.5, label=model)

ax1.set_xlabel("Kling-Gupta Efficiency (KGE)")
ax1.set_ylabel("Cumulative probability")
ax1.set_title("CDF of Station Kling-Gupta Efficiency")
ax1.set_xlim(0, 1.0)

ax1.text(
    gr4j_out["median"], 0.57,
    f"GR4J median = {gr4j_out['median']:.2f}",
    ha="right"
)
ax1.text(
    lstm_out["median"], 0.32,
    f"LSTM (Baseline 2)\nmedian = {lstm_out['median']:.2f}",
    ha="left"
)

ax1.legend(loc="upper left")
ax1.grid(False)

# ax1.text(
#     0.02, 1.03,
#     f"Excluded (KGE < 0): GR4J={gr4j_out['excluded']} | LSTM={lstm_out['excluded']}",
#     transform=ax1.transAxes,
#     fontsize=9
# )


# -------- panel 2: ratio-to-baseline faceted boxplots --------
subgs = gs[0, 1].subgridspec(1, 3, wspace=0.25)
bin_order = ["< 0.6", "0.6 to 0.75", "> 0.75"]
axes_mid = []

for i, bin_name in enumerate(bin_order):
    ax = fig.add_subplot(subgs[0, i])
    axes_mid.append(ax)

    subset = kge_ratio[kge_ratio["baseline_bin"] == bin_name].copy()

    if len(subset) > 0:
        x_pos = 1

        for y in subset["ratio_to_baseline"]:
            ax.plot([x_pos, x_pos], [1.0, y], color="0.85", alpha=0.6, linewidth=0.6)

        ax.boxplot(
            subset["ratio_to_baseline"],
            positions=[x_pos],
            widths=0.55,
            patch_artist=False,
            showfliers=True
        )

        ax.scatter(
            [x_pos] * len(subset),
            subset["ratio_to_baseline"],
            alpha=0.35,
            s=18
        )

    ax.axhline(1, linestyle="--", linewidth=0.8)

    count_row = bin_counts[bin_counts["baseline_bin"] == bin_name]
    if not count_row.empty:
        ax.text(1, 1.24, count_row["label"].iloc[0], ha="center", va="top")

    ax.set_title(str(bin_name))
    ax.set_xlim(0.5, 1.5)
    ax.set_ylim(0, 1.26)
    ax.set_xticks([1])
    ax.set_xticklabels(["Baseline 2: LSTM"])

    if i == 0:
        ax.set_ylabel("KGE / GR4J KGE")
    else:
        ax.set_ylabel("")
        ax.set_yticklabels([])

axes_mid[1].text(
    1.0, 1.34,
    "Performance versus GR4J baseline by baseline KGE bin",
    ha="center", va="bottom", transform=axes_mid[1].transData, fontsize=12
)
# axes_mid[1].text(
#     1.0, 1.285,
#     "Dashed line = parity with GR4J; values > 1 outperform GR4J.\nNegative KGE removed",
#     ha="center", va="bottom", transform=axes_mid[1].transData, fontsize=9
# )


# -------- panel 3: training history --------
ax3 = fig.add_subplot(gs[0, 2])

# detect metric
if {"mae", "val_mae"}.issubset(history_all.columns):
    train_col, val_col = "mae", "val_mae"
    ylabel = "MAE"
    title = "Training History (Ensemble MAE)"
elif {"mse", "val_mse"}.issubset(history_all.columns):
    train_col, val_col = "mse", "val_mse"
    ylabel = "MSE"
    title = "Training History (Ensemble MSE)"
else:
    raise ValueError("No recognized metrics found")

# ---- thin lines per ensemble ----
for _, g in history_all.groupby("ensemble"):
    ax3.plot(g["epoch"], g[train_col], color="C0", alpha=0.2, linewidth=0.8)
    ax3.plot(g["epoch"], g[val_col], color="C1", alpha=0.2, linewidth=0.8)

# ---- mean curve (clean + aligned) ----
mean_df = history_all.groupby("epoch")[[train_col, val_col]].mean().reset_index()

ax3.plot(mean_df["epoch"], mean_df[train_col], color="C0", linewidth=2, label="Train (mean)")
ax3.plot(mean_df["epoch"], mean_df[val_col], color="C1", linewidth=2, label="Val (mean)")

# ---- axis control (now trivial) ----
ax3.set_xlim(history_all["epoch"].min(), history_all["epoch"].max())

y_vals = history_all[[train_col, val_col]].values.flatten()
y_min = np.nanpercentile(y_vals, 1)
y_max = np.nanpercentile(y_vals, 99)
ax3.set_ylim(y_min, y_max)

# clean ticks
from matplotlib.ticker import MaxNLocator
ax3.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
ax3.yaxis.set_major_locator(MaxNLocator(nbins=5))

ax3.set_xlabel("Epoch")
ax3.set_ylabel(ylabel)
ax3.set_title(title)
ax3.legend(loc="best")
ax3.grid(False)

plt.tight_layout()
plt.show()