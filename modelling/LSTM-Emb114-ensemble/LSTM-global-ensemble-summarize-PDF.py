import math
import os
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# tf.config.set_visible_devices([], "GPU")  # force to CPU mode

# =========================================================
# Static basin data
# =========================================================
dfloc = pd.read_csv('dat/locSW.csv')
locToint = dfloc.set_index("LOC_ID")["INT_ID"].to_dict()
locTokm2 = dfloc.set_index("LOC_ID")["DA2023"].to_dict()
locTonam = dfloc.set_index("LOC_ID")["LOC_NAME"].to_dict()

dfloc_train = pd.read_csv('dat/06getTestBasins-train_gauges.csv') #03-getTestBasins-train_gauges.csv')
locToint_train = set(dfloc_train["LOC_ID"].to_list())

# dfstatic = pd.read_csv('dat/04featureEngineering.csv') #01-basin-characteristics.csv')  # static watershed attributes
dfstatic = pd.read_csv('dat/embeddings_desc_gpt-4o-mini_2048_openai90.csv')# .iloc[:,:20]  # embeddings


# =========================================================
# Metrics
# =========================================================
def kge(sim, obs):
    sim = np.asarray(sim, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)

    m = np.isfinite(sim) & np.isfinite(obs)
    sim = sim[m]
    obs = obs[m]

    if sim.size < 3: return np.nan

    r = np.corrcoef(sim, obs)[0, 1]
    beta = sim.mean() / obs.mean() if obs.mean() != 0 else np.nan
    gamma = (sim.std() / sim.mean()) / (obs.std() / obs.mean()) if sim.mean() != 0 else np.nan

    if not np.isfinite(r) or not np.isfinite(beta) or not np.isfinite(gamma): return np.nan

    return 1.0 - np.sqrt((r - 1) ** 2 + (beta - 1) ** 2 + (gamma - 1) ** 2)

def nse(sim, obs):
    sim = np.asarray(sim, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)

    m = np.isfinite(sim) & np.isfinite(obs)
    sim = sim[m]
    obs = obs[m]
    if sim.size < 3: return np.nan
    obs_mean = obs.mean()

    # denominator: variance of observations
    denom = np.sum((obs - obs_mean) ** 2)
    if denom == 0: return np.nan

    # numerator: squared errors
    num = np.sum((sim - obs) ** 2)
    nse_val = 1.0 - (num / denom)
    if not np.isfinite(nse_val): return np.nan
    return nse_val    

def rmse(sim, obs):
    sim = np.asarray(sim, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    m = np.isfinite(sim) & np.isfinite(obs)
    if m.sum() == 0:
        return np.nan
    return np.sqrt(np.mean((sim[m] - obs[m]) ** 2))

def mae(sim, obs):
    sim = np.asarray(sim, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    m = np.isfinite(sim) & np.isfinite(obs)
    if m.sum() == 0:
        return np.nan
    return np.mean(np.abs(sim[m] - obs[m]))

def bias_ratio(sim, obs):
    sim = np.asarray(sim, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    m = np.isfinite(sim) & np.isfinite(obs)
    if m.sum() == 0:
        return np.nan
    obs_mean = np.mean(obs[m])
    if obs_mean == 0:
        return np.nan
    return np.mean(sim[m]) / obs_mean


# =========================================================
# Load ensemble models + scalers
# =========================================================
n_ensemble = 9
models, scs = [], []
for k in range(1, n_ensemble + 1):
    kfp = f"lstm-global-concat_{k:02d}.keras"
    if not os.path.exists(kfp):
        raise FileNotFoundError(f"Missing ensemble member: {kfp}")
    models.append(keras.models.load_model(kfp))

    zfp = f"lstm-global-concat-scalers_{k:02d}.npz"
    if not os.path.exists(zfp):
        raise FileNotFoundError(f"Missing scaler file: {zfp}")
    scs.append(np.load(zfp))

print(f"Loaded {len(models)} ensemble members.")

# Sequence length should be consistent across members
L = int(scs[0]["sequence_length"][0])

# Number of met vars from scaler
nx = int(scs[0]["met_mean"].shape[0])

# Number of static vars from dfstatic
nz = dfstatic.shape[1] - 1


# =========================================================
# Build per-basin dataset for FULL simulation
# Raw ds only: no standardization here
# =========================================================
def make_basin_dataset_full_raw(met, flow, static, batch_size=512):
    T = met.shape[0]
    if T <= L: return None, None, None

    y_all = flow[L - 1:]   # length = T - L + 1

    ds = keras.utils.timeseries_dataset_from_array(
        data=met,
        targets=y_all,
        sequence_length=L,
        sequence_stride=1,
        shuffle=False,
        batch_size=batch_size,
    )

    static_tf = tf.constant(static, dtype=tf.float32)

    def add_static(X, y):
        b = tf.shape(X)[0]
        t = tf.shape(X)[1]
        s = tf.broadcast_to(static_tf, [b, t, tf.shape(static_tf)[0]])
        X = tf.concat([X, s], axis=-1)
        return X, y

    ds = ds.map(add_static, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

    steps = int(math.ceil(y_all.size / batch_size))
    ds_X = ds.map(lambda X, y: X, num_parallel_calls=tf.data.AUTOTUNE)

    return ds_X, y_all, steps


# =========================================================
# Apply member-specific normalization
# =========================================================
def standardize_for_member(ds_X_raw, sc):
    met_mean = tf.constant(sc["met_mean"], dtype=tf.float32)
    met_std = tf.constant(sc["met_std"], dtype=tf.float32)
    static_mean = tf.constant(sc["static_mean"], dtype=tf.float32)
    static_std = tf.constant(sc["static_std"], dtype=tf.float32)

    def _standardize(X):
        Xm = (X[:, :, :nx] - met_mean) / met_std
        Xs = (X[:, :, nx:] - static_mean) / static_std
        return tf.concat([Xm, Xs], axis=-1)

    return ds_X_raw.map(_standardize, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


# =========================================================
# Prediction helper
# Each member gets its own scaler
# =========================================================
def predict_ensemble_median(models, scs, ds_X_raw, steps):
    member_preds = []

    for k, model in enumerate(models):
        ds_member = standardize_for_member(ds_X_raw, scs[k])

        y_pred = model.predict(ds_member, steps=steps, verbose=0)

        if y_pred.ndim == 3:
            y_pred = y_pred[:, -1, 0]
        elif y_pred.ndim == 2:
            y_pred = y_pred[:, 0]
        else:
            y_pred = y_pred.reshape(-1)

        y_pred = np.expm1(y_pred)
        y_pred[y_pred < 0] = np.nan
        # y_pred = np.maximum(y_pred, 0.0)
        member_preds.append(y_pred)

    member_preds = np.stack(member_preds, axis=0)  # (n_models, n_days)

    y_pred_med = np.nanmedian(member_preds, axis=0)
    y_pred_mean = np.nanmean(member_preds, axis=0)
    y_pred_std = np.nanstd(member_preds, axis=0)

    return y_pred_med, y_pred_mean, y_pred_std, member_preds


# =========================================================
# Produce PDF + outputs
# =========================================================
pdf_path = "lstm-global-concat-ensemble-mean_hydrographs_all_basins.pdf"
results = []
member_results_dict = {m: [] for m in range(n_ensemble)}
basin_summary = []
# full_series_list = []

with PdfPages(pdf_path) as pdf:
    for i, row in dfstatic.iterrows():
        lid = int(row["LOC_ID"])
        if lid not in locToint: 
            print('skipping 1: {}'.format(lid))
            continue

        iid = locToint[lid]

        try:
            df = pd.read_csv(f"dat/training/{iid}.csv")
        except FileNotFoundError:
            print('skipping 2: {} {}'.format(lid, iid))
            continue

        zero_shot = lid not in locToint_train

        static = dfstatic.iloc[i, -nz:].to_numpy().astype("float32")
        met = df.iloc[:, -nx:].to_numpy().astype("float32")

        flow = df.iloc[:, 1].to_numpy().astype("float32") / locTokm2[lid]
        flow[flow < 0] = np.nan

        ds_X_raw, y_all, steps = make_basin_dataset_full_raw(met, flow, static, batch_size=2048)
        if ds_X_raw is None or y_all is None or y_all.size < 90: continue

        y_pred_med, y_pred_mean, y_pred_std, member_preds = predict_ensemble_median(
            models=models,
            scs=scs,
            ds_X_raw=ds_X_raw,
            steps=steps,
        )

        # metrics on observed days only
        k = kge(y_pred_mean, y_all)
        k_med = kge(y_pred_med, y_all)
        ns = nse(y_pred_mean, y_all)
        ns_med = nse(y_pred_med, y_all)
        br = bias_ratio(y_pred_mean, y_all)
        basin_rmse = rmse(y_pred_mean, y_all)
        basin_mae = mae(y_pred_mean, y_all)

        obs_mask = np.isfinite(y_all)
        mean_spread_obs = np.nanmean(y_pred_std[obs_mask]) if obs_mask.any() else np.nan
        median_spread_obs = np.nanmedian(y_pred_std[obs_mask]) if obs_mask.any() else np.nan

        n_obs = int(obs_mask.sum())
        n_sim_days = int(len(y_pred_mean))

        results.append({
            "INT_ID": iid,
            "LOC_ID": lid,
            "KGE": float(k),
            "KGE_median": float(k_med),
            "NSE": float(ns),
            "NSE_median": float(ns_med),           
            "n_obs": n_obs,
            "n_sim_days": n_sim_days,
            "ensemble_median_mean_flow": float(np.nanmean(y_pred_med)),
            "ensemble_member_std_mean": float(np.nanmean(y_pred_std)),
            "zero_shot": bool(zero_shot),
        })

        # per-member metrics
        for m in range(member_preds.shape[0]):
            y_pred_member = member_preds[m, :]
            k_member = kge(y_pred_member, y_all)
            ns_member = nse(y_pred_member, y_all)
            member_results_dict[m].append({
                "INT_ID": iid,
                "LOC_ID": lid,
                "KGE": float(k_member) if np.isfinite(k_member) else np.nan,
                "NSE": float(ns_member) if np.isfinite(ns_member) else np.nan,
                "n_obs": n_obs,
                "n_sim_days": n_sim_days,
                "zero_shot": bool(zero_shot),
            })  

        basin_summary.append({
            "LOC_ID": lid,
            "INT_ID": iid,
            "LOC_NAME": locTonam[lid],
            "zero_shot": bool(zero_shot),
            "KGE": float(k),
            "NSE": float(ns),
            "bias_ratio": float(br) if np.isfinite(br) else np.nan,
            "RMSE_mmday_area_norm": float(basin_rmse) if np.isfinite(basin_rmse) else np.nan,
            "MAE_mmday_area_norm": float(basin_mae) if np.isfinite(basin_mae) else np.nan,
            "mean_ensemble_spread_mmday_area_norm": float(mean_spread_obs) if np.isfinite(mean_spread_obs) else np.nan,
            "median_ensemble_spread_mmday_area_norm": float(median_spread_obs) if np.isfinite(median_spread_obs) else np.nan,
            "mean_observed_mmday_area_norm": float(np.nanmean(y_all[obs_mask])) if obs_mask.any() else np.nan,
            "mean_predicted_mmday_area_norm": float(np.nanmean(y_pred_mean[obs_mask])) if obs_mask.any() else np.nan,
            "n_obs": n_obs,
            "n_sim_days": n_sim_days,
        })

        # sim_dates = df["Date"].iloc[L - 1:].reset_index(drop=True)
        # basin_series = pd.DataFrame({
        #     "Date": sim_dates,
        #     "LOC_ID": lid,
        #     "INT_ID": iid,
        #     "LOC_NAME": locTonam[lid],
        #     "Observed_m3s": y_all * locTokm2[lid],
        #     "Pred_median_m3s": y_pred_med * locTokm2[lid],
        #     "Pred_mean_m3s": y_pred_mean * locTokm2[lid],
        #     "Pred_sd_m3s": y_pred_std * locTokm2[lid],
        #     "Observed_mmday_area_norm": y_all,
        #     "Pred_median_mmday_area_norm": y_pred_med,
        #     "Pred_mean_mmday_area_norm": y_pred_mean,
        #     "Pred_sd_mmday_area_norm": y_pred_std,
        # })
        # full_series_list.append(basin_series)


        # plot
        fig, ax = plt.subplots(figsize=(11, 4))

        x = np.arange(len(y_pred_mean))
        obs_plot = y_all * locTokm2[lid]
        pred_plot = y_pred_mean * locTokm2[lid]
        lower = (y_pred_mean - y_pred_std) * locTokm2[lid]
        upper = (y_pred_mean + y_pred_std) * locTokm2[lid]

        ax.plot(obs_plot, label="Observed", color="black", linewidth=1.0)
        ax.plot(pred_plot, label="LSTM ensemble mean", color="tab:blue", linewidth=1.2)
        ax.fill_between(x, lower, upper, alpha=0.2, label="±1 ensemble SD")

        if zero_shot:
            ax.set_title(f"{locTonam[lid]}¹  |  KGE = {k:.2f}  |  bias = {br:.2f}  |  obs n = {n_obs}", fontsize=11)
        else:
            ax.set_title(f"{locTonam[lid]}  |  KGE = {k:.2f}  |  bias = {br:.2f}  |  obs n = {n_obs}", fontsize=11)

        ax.set_ylabel("Runoff (m³/s)")
        ax.set_xlabel("Time step")
        ax.legend()
        ax.grid(alpha=0.3)

        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

# =========================================================
# Save outputs
# =========================================================
df_kge = pd.DataFrame(results).sort_values("KGE", ascending=False)
df_kge.to_csv("lstm-global-concat-ensemble-mean_kge_all_basins.csv", index=False)

df_kge = pd.DataFrame(results).sort_values("KGE_median", ascending=False)
df_kge.to_csv("lstm-global-concat-ensemble-median_kge_all_basins.csv", index=False)

df_basin_summary = pd.DataFrame(basin_summary).sort_values("KGE", ascending=False)
df_basin_summary.to_csv("lstm-global-concat-ensemble-mean_basin_summary.csv", index=False)

for m in range(n_ensemble):
    df_member = pd.DataFrame(member_results_dict[m]).sort_values("KGE", ascending=False)
    fname = "lstm-global-concat-member_{:02d}_kge_all_basins.csv".format(m+1)
    df_member.to_csv(fname, index=False)
    print(f"Saved CSV: {fname}")

# if full_series_list:
#     df_full = pd.concat(full_series_list, ignore_index=True)
#     df_full.to_csv("lstm-global-concat-ensemble-mean_full_daily_simulations.csv", index=False)
#     print("Saved CSV: lstm-global-concat-ensemble-mean_full_daily_simulations.csv")

print(f"Saved PDF: {pdf_path}")
print("Saved CSV: lstm-global-concat-ensemble-mean_kge_all_basins.csv")
print("Saved CSV: lstm-global-concat-ensemble-mean_basin_summary.csv")