from pathlib import Path
import pandas as pd

rootdir = Path("O:/")
subdirs = ["GR4J00", "GR4J01", "GR4J02", "GR4J03"]
metrics = ["DIAG_KLING_GUPTA", "DIAG_NASH_SUTCLIFFE", "DIAG_PCT_BIAS"]

rows = []
for b in subdirs:
    for p in (rootdir / b).glob("*_CALIB/best/*_Diagnostics.csv"):
        station = p.parents[1].name.replace("_CALIB", "")
        d = pd.read_csv(p).loc[0, metrics].to_dict()
        rows.append({"batch": b, "station": station, **d})

# station-maximum KGE
df = pd.DataFrame(rows).sort_values(["station", "batch"])
kge_max = (
    df.groupby("station")["DIAG_KLING_GUPTA"]
      .max()
      .dropna()
      .to_csv("summarizeGR4J.csv")
)

print("Wrote summarizeGR4J.csv")



# # Histogram
# import pandas as pd
# import matplotlib.pyplot as plt

# df = pd.read_csv("summarizeGR4J.csv")

# # exclude negative values
# excluded = (kge_max < 0).sum()
# kge_pos = kge_max[kge_max >= 0]

# # histogram
# plt.figure()
# plt.hist(kge_pos, bins=30)
# plt.xlabel("Station-maximum KGE (KGE ≥ 0)")
# plt.ylabel("Number of stations")
# plt.title("Distribution of Station-Maximum Kling–Gupta Efficiency")

# # annotation
# plt.text(
#     0.02, 0.95,
#     f"Excluded stations (KGE < 0): {excluded}",
#     transform=plt.gca().transAxes,
#     verticalalignment="top"
# )

# plt.show()



# # CDF
# import pandas as pd
# import matplotlib.pyplot as plt
# import numpy as np

# df = pd.read_csv("summarizeGR4J.csv")

# # exclude negative values
# excluded = (kge_max < 0).sum()
# kge_pos = np.sort(kge_max[kge_max >= 0].values)

# # empirical CDF
# cdf = np.arange(1, len(kge_pos) + 1) / len(kge_pos)

# median_kge = np.median(kge_pos)

# plt.figure()
# plt.plot(kge_pos, cdf, label="Empirical CDF")

# # reference lines
# # plt.axvline(0.5, linestyle="--", linewidth=1, label="KGE = 0.5")
# plt.axvline(median_kge, linestyle=":", linewidth=1.5,
#             label=f"Median KGE = {median_kge:.2f}")

# plt.xlabel("Station-maximum KGE (KGE ≥ 0)")
# plt.ylabel("Cumulative probability")
# plt.title("CDF of Station-Maximum Kling-Gupta Efficiency")

# # annotation
# plt.text(
#     0.02, 0.05,
#     f"Excluded stations (KGE < 0): {excluded}",
#     transform=plt.gca().transAxes,
#     verticalalignment="bottom"
# )

# plt.legend()
# plt.grid(True)
# plt.show()

