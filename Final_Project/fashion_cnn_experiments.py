# Fashion-MNIST CNN experiments
# Author: Shujath Ali Ansari Mohammed - BA-64061 Advanced Machine Learning, Final Project
#
# Four experiments:
#   E1  baseline CNN trained for a fixed 30 epochs (no early stopping)
#   E2  same CNN with EarlyStopping (patience=3, restore best weights)
#   E3  automatic hyperparameter search with Keras Tuner (Hyperband)
#   E4  best tuned model retrained with EarlyStopping + ReduceLROnPlateau
# Training is monitored with TensorBoard and CSVLogger callbacks.
# All results are printed at the end as one JSON block.

import os, json, time
import numpy as np
import tensorflow as tf
import keras
from keras import layers
import keras_tuner as kt

SEED = 42
keras.utils.set_random_seed(SEED)
QUICK = os.environ.get("QUICK_TEST") == "1"   # used only for a fast local check

# ---------------- data ----------------
if QUICK:
    rng = np.random.default_rng(0)
    x_train_full = rng.integers(0, 255, (3000, 28, 28)).astype("uint8")
    y_train_full = rng.integers(0, 10, 3000)
    x_test = rng.integers(0, 255, (500, 28, 28)).astype("uint8")
    y_test = rng.integers(0, 10, 500)
else:
    (x_train_full, y_train_full), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

class_names = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

data_info = {
    "train_full_shape": list(x_train_full.shape),
    "test_shape": list(x_test.shape),
    "pixel_min": int(x_train_full.min()), "pixel_max": int(x_train_full.max()),
    "pixel_mean": float(x_train_full.mean()), "pixel_std": float(x_train_full.std()),
    "train_class_counts": np.bincount(y_train_full, minlength=10).tolist(),
    "test_class_counts": np.bincount(y_test, minlength=10).tolist(),
}

# scale to [0,1], add channel axis, hold out last 10,000 training images for validation
x_train_full = (x_train_full.astype("float32") / 255.0)[..., None]
x_test = (x_test.astype("float32") / 255.0)[..., None]
n_val = 500 if QUICK else 10000
x_train, y_train = x_train_full[:-n_val], y_train_full[:-n_val]
x_val, y_val = x_train_full[-n_val:], y_train_full[-n_val:]
data_info["split"] = {"train": len(x_train), "val": len(x_val), "test": len(x_test)}

BATCH = 128
LOG_ROOT = "logs"
os.makedirs(LOG_ROOT, exist_ok=True)

def monitors(name):
    """TensorBoard + CSV logging for one run."""
    return [keras.callbacks.TensorBoard(log_dir=f"{LOG_ROOT}/tb/{name}"),
            keras.callbacks.CSVLogger(f"{LOG_ROOT}/{name}.csv")]

def baseline_model():
    model = keras.Sequential([
        keras.Input((28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

def hist_dict(h):
    return {k: [round(float(v), 5) for v in vals] for k, vals in h.history.items()}

results = {"data": data_info, "tf_version": tf.__version__,
           "gpu": len(tf.config.list_physical_devices("GPU")) > 0}
EPOCHS = 3 if QUICK else 30

# ---------------- E1: baseline, fixed epochs ----------------
keras.utils.set_random_seed(SEED)
m1 = baseline_model()
results["params_baseline"] = int(m1.count_params())
t0 = time.time()
h1 = m1.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=EPOCHS,
            batch_size=BATCH, callbacks=monitors("E1_baseline"), verbose=2)
t1 = time.time() - t0
test1 = m1.evaluate(x_test, y_test, verbose=0)
results["E1"] = {"history": hist_dict(h1), "time_s": round(t1, 1),
                 "epochs_run": len(h1.history["loss"]),
                 "test_loss": round(test1[0], 4), "test_acc": round(test1[1], 4)}

# ---------------- E2: same model + early stopping ----------------
keras.utils.set_random_seed(SEED)
m2 = baseline_model()
es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
t0 = time.time()
h2 = m2.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=EPOCHS,
            batch_size=BATCH, callbacks=monitors("E2_earlystop") + [es], verbose=2)
t2 = time.time() - t0
test2 = m2.evaluate(x_test, y_test, verbose=0)
results["E2"] = {"history": hist_dict(h2), "time_s": round(t2, 1),
                 "epochs_run": len(h2.history["loss"]),
                 "best_epoch": int(np.argmin(h2.history["val_loss"])) + 1,
                 "test_loss": round(test2[0], 4), "test_acc": round(test2[1], 4)}

# ---------------- E3: Keras Tuner Hyperband ----------------
def build_tuned(hp):
    model = keras.Sequential([keras.Input((28, 28, 1))])
    f = hp.Choice("filters", [32, 64])
    for i in range(hp.Int("conv_blocks", 1, 3)):
        model.add(layers.Conv2D(f * (2 ** i), 3, padding="same", activation="relu"))
        if hp.Boolean("batch_norm"):
            model.add(layers.BatchNormalization())
        model.add(layers.MaxPooling2D())
    model.add(layers.Flatten())
    model.add(layers.Dense(hp.Choice("dense_units", [64, 128, 256]), activation="relu"))
    model.add(layers.Dropout(hp.Float("dropout", 0.0, 0.5, step=0.1)))
    model.add(layers.Dense(10, activation="softmax"))
    lr = hp.Float("learning_rate", 1e-4, 1e-2, sampling="log")
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

tuner = kt.Hyperband(build_tuned, objective="val_accuracy",
                     max_epochs=3 if QUICK else 12, factor=3, seed=SEED,
                     directory="tuning", project_name="fashion_hb", overwrite=True)
t0 = time.time()
tuner.search(x_train, y_train, validation_data=(x_val, y_val), batch_size=BATCH,
             callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=2),
                        keras.callbacks.TensorBoard(log_dir=f"{LOG_ROOT}/tb/E3_tuner")],
             verbose=0)
t3 = time.time() - t0
trials = []
for t in tuner.oracle.trials.values():
    trials.append({"hp": t.hyperparameters.values,
                   "score": None if t.score is None else round(float(t.score), 4)})
best_hp = tuner.get_best_hyperparameters(1)[0].values
results["E3"] = {"time_s": round(t3, 1), "n_trials": len(trials), "best_hp": best_hp,
                 "top5": sorted([x for x in trials if x["score"] is not None],
                                key=lambda x: -x["score"])[:5],
                 "all_scores": [x["score"] for x in trials]}

# ---------------- E4: best model, full training ----------------
keras.utils.set_random_seed(SEED)
m4 = tuner.hypermodel.build(tuner.get_best_hyperparameters(1)[0])
results["params_tuned"] = int(m4.count_params())
cbs = monitors("E4_tuned_final") + [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5)]
t0 = time.time()
h4 = m4.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=EPOCHS,
            batch_size=BATCH, callbacks=cbs, verbose=2)
t4 = time.time() - t0
test4 = m4.evaluate(x_test, y_test, verbose=0)
pred = np.argmax(m4.predict(x_test, verbose=0), axis=1)
cm = tf.math.confusion_matrix(y_test, pred, num_classes=10).numpy()
per_class = (cm.diagonal() / cm.sum(axis=1)).round(4).tolist()
results["E4"] = {"history": hist_dict(h4), "time_s": round(t4, 1),
                 "epochs_run": len(h4.history["loss"]),
                 "best_epoch": int(np.argmin(h4.history["val_loss"])) + 1,
                 "test_loss": round(test4[0], 4), "test_acc": round(test4[1], 4),
                 "confusion_matrix": cm.tolist(), "per_class_acc": per_class}

m4.save("fashion_cnn_tuned.keras")
with open("results.json", "w") as fh:
    json.dump(results, fh, default=str)
print("===RESULTS_JSON_START===")
print(json.dumps(results, default=str))
print("===RESULTS_JSON_END===")
