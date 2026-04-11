import argparse
import pandas as pd
import numpy as np
import tensorflow as tf
import keras
from keras import layers


# Hyperparameters
sequence_length = 365
batch_size = 512
train_frac = 0.8
n_epoch = 50
dropout_dense = 0.2
shuffle_buffer = 20_000



# get ensemble info
parser = argparse.ArgumentParser()
parser.add_argument("--ensemble_id", type=str, required=True)
parser.add_argument("--seed", type=int, required=True)
args = parser.parse_args()
ensemble_id = args.ensemble_id
seed = args.seed



# Static basin data
nx = 5 # number of sequential variables [Tx,Tn,Rf,Sf,Sm]
dfloc = pd.read_csv('dat/locSW.csv')
dfloc["LOC_NAME_norm"] = dfloc["LOC_NAME"].str.replace(" ", "-", regex=False).str.replace("'", "", regex=False) # clean names
locToint = dfloc.set_index("LOC_ID")["INT_ID"].to_dict()
locTokm2 = dfloc.set_index("LOC_ID")["DA2023"].to_dict()
dfloc_train = pd.read_csv('dat/06getTestBasins-train_gauges.csv')
locToint_train = dfloc_train.set_index("LOC_ID")["INT_ID"].to_dict()
# dfstatic = pd.read_csv('dat/04featureEngineering.csv') # static watershed attributes (Baseline 2)
dfstatic = pd.read_csv('dat/embeddings_desc_gpt-4o-mini_2048_openai90.csv') #.iloc[:,:20] # static watershed attributes




# choose basin split
nz = dfstatic.shape[1]-1
train_all = None
val_all   = None
static_train_list = []  # for static scaling stats (training basins only)
n_train_samples = 0
n_val_samples = 0
met_sum = None
met_sumsq = None
met_count = 0
nsta,nt,ndat=0,0,0
L = sequence_length
for i, row in dfstatic.iterrows():
    lid = int(row["LOC_ID"])

    if lid not in locToint_train: continue

    iid = locToint[lid]
    static = dfstatic.iloc[i, -nz:].to_numpy()

    dftem = pd.read_csv(f"dat/training/{iid}.csv") # same data used for GR4J
    met_data = dftem.iloc[:, -nx:].to_numpy().astype("float32")
    T = met_data.shape[0]
    if T <= L: continue
    flow_data = dftem.iloc[:, 1].to_numpy().astype("float32") / locTokm2[lid] # normalize by basin area
    flow_data[flow_data<0] = np.nan
    flow_data = np.log1p(flow_data)

    targets = flow_data[L-1:]
    n_seq = targets.shape[0]

    # targets will have NaNs, determining indices to mask out samples
    valid = np.isfinite(targets)
    n_valid = int(valid.sum())
    n_val_valid = int((1 - train_frac) * n_valid)
    cum = np.cumsum(valid)
    b = int(np.searchsorted(cum, n_val_valid, side="right"))
    val_finite   = int(cum[b-1]) if b > 0 else 0
    train_finite = n_valid - val_finite
    if val_finite < 10 or train_finite < 10: continue # minimum data length [days]

    nsta+=1
    n_train_samples += train_finite
    n_val_samples   += val_finite
    ndat+=dftem["Flow"].count() # excludes NaNs
    nt+=len(dftem.index)

    def make_ds(start_i, end_i):
        ds = keras.utils.timeseries_dataset_from_array(
            data=met_data,
            targets=targets,
            sequence_length=L,
            sequence_stride=1,
            shuffle=False,
            batch_size=batch_size,
            start_index=start_i,
            end_index=end_i,  # exclusive (sequence start indices)
        )
        ds = ds.unbatch().filter(lambda X, y: tf.math.is_finite(y))
        return ds

    # training on recent as to keep model trained on recent climate, validate with the past
    ds_train = make_ds(b, n_seq)
    ds_val   = make_ds(0, b)
    

    # accumulate met scaling stats from training only
    for X, _ in ds_train.batch(batch_size):
        X2 = tf.reshape(tf.cast(X, tf.float64), [-1, tf.shape(X)[-1]])
        s  = tf.reduce_sum(X2, axis=0)
        ss = tf.reduce_sum(tf.square(X2), axis=0)
        c  = tf.shape(X2)[0].numpy()

        if met_sum is None:
            met_sum = s
            met_sumsq = ss
        else:
            met_sum += s
            met_sumsq += ss
        met_count += c

    static_train_list.append(static)
    static_tf = tf.constant(static, dtype=tf.float32)

    def add_static(X, y):
        t = tf.shape(X)[0]
        s = tf.broadcast_to(static_tf[None, :], [t, tf.shape(static_tf)[0]])   # (T, nz)
        X = tf.concat([X, s], axis=-1)                                         # (T, F+nz)
        return X, y

    ds_train = ds_train.map(add_static)
    ds_val   = ds_val.map(add_static)

    train_all = ds_train if train_all is None else train_all.concatenate(ds_train)
    val_all   = ds_val   if val_all   is None else val_all.concatenate(ds_val)


# standardize stats
met_mean = tf.cast(met_sum / met_count, tf.float32)
met_var  = tf.cast(met_sumsq / met_count - tf.square(tf.cast(met_sum / met_count, tf.float64)), tf.float32)
met_std  = tf.sqrt(tf.maximum(met_var, 1e-12))

static_train = np.stack(static_train_list, axis=0)  # (n_basins, nz)
static_mean = tf.constant(static_train.mean(axis=0), dtype=tf.float32)
static_std  = tf.constant(static_train.std(axis=0) + 1e-6, dtype=tf.float32)

# save stats
np.savez(
    "lstm-global-concat-scalers_{}.npz".format(str(ensemble_id)),
    met_mean=met_mean.numpy(),
    met_std=met_std.numpy(),
    static_mean=static_mean.numpy(),
    static_std=static_std.numpy(),
    sequence_length=np.array([sequence_length], dtype=np.int32),
)

# standardize then shuffle the training batch
def standardize_concat(X, y):
    Xm = (X[:, :nx] - met_mean) / met_std
    Xs = (X[:, nx:] - static_mean) / static_std
    return tf.concat([Xm, Xs], axis=-1), y

train_all = (
    train_all
      .map(standardize_concat, num_parallel_calls=tf.data.AUTOTUNE)
      .shuffle(shuffle_buffer, seed=seed, reshuffle_each_iteration=False)
      .batch(batch_size, drop_remainder=True)
      .repeat()
      .prefetch(tf.data.AUTOTUNE)
)

val_all = (
    val_all
      .map(standardize_concat, num_parallel_calls=tf.data.AUTOTUNE)
      .batch(batch_size)
      .prefetch(tf.data.AUTOTUNE)
)

steps_per_epoch = n_train_samples // batch_size  # because drop_remainder=True
validation_steps = int(np.ceil(n_val_samples / batch_size))  # because val keeps remainder


with open("training_log_member_{}.txt".format(str(ensemble_id)), "w") as f:
    f.write('Ensemble member {}:\n'.format(str(ensemble_id)))
    f.write('{} of {} modelled, {:,} total observations\n'.format(nsta, len(dfstatic.index), ndat))
    f.write("  train samples: {:,} steps/epoch: {:,}\n".format(n_train_samples, steps_per_epoch))
    f.write("  val samples: {:,} val steps: {:,}\n".format(n_val_samples, validation_steps))


# Build model
inputs = keras.Input(shape=(sequence_length, nx+nz), name="seq_concat_static")

# sequence encoder
x = layers.LSTM(128)(inputs)

# MLP head
x = layers.Dense(64, activation="relu", name="MLP_head")(x)
x = layers.Dropout(dropout_dense, name="dropout")(x)


outputs = layers.Dense(1, name="flow_hat")(x)

model = keras.Model(inputs, outputs)
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3), #(learning_rate=5e-4, clipnorm=1.),
    loss="mse",
    metrics=[keras.metrics.MeanAbsoluteError(name="mae")]
)
model.summary()


# Fit model
callbacks = [
    keras.callbacks.ModelCheckpoint("lstm-global-concat_{}.keras".format(str(ensemble_id)), save_best_only=True, monitor="val_loss"),
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True), # verbose=1, min_delta=1e-6,
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
]

history = model.fit(
    train_all,
    validation_data=val_all,
    epochs=n_epoch,
    steps_per_epoch=steps_per_epoch,
    validation_steps=validation_steps,
    callbacks=callbacks,
)


# report history
loss = history.history["loss"]
val_loss = history.history["val_loss"]
loss_mae = history.history["mae"]
val_mae = history.history["val_mae"]
epochs = range(1, len(loss) + 1)

pd.DataFrame({
    "epoch": epochs,
    "mse": loss,
    "val_mse": val_loss,
    "mae": loss_mae,
    "val_mae": val_mae        
}).to_csv("lstm-global-concat_training_history_{}.csv".format(str(ensemble_id)), index=False)
