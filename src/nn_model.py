"""Neural network (Keras MLP) with a hyperparameter search and EarlyStopping.

Design
  features    the same 10-feature keep set as the gradient boosting model
  preprocess  log1p, then StandardScaler; the scaler is fit on TRAIN only
  weighting   cell weights (each source-and-label cell has equal total weight)
  early stop  monitors val_loss on the frozen VALIDATION split; restores best weights
  selection   spam F1 on validation, the same metric as the gradient boosting model

Stages (run from the project root)
  python src/nn_model.py tune   grid search on validation; writes nn_tuning_log.csv
                                and nn_frozen_config.json. Refuses if test was scored.
  python src/nn_model.py final  refit the frozen config on train, score test once;
                                writes nn_test_result.json. Run only after clustering
                                is tuned, so test is scored once for all models.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

from train_model import KEEP, SPLITS, FEATURES, cell_weights, load, metrics, sha256

NN_LOG = "data/processed/nn_tuning_log.csv"
NN_FROZEN = "data/processed/nn_frozen_config.json"
NN_RESULT = "data/processed/nn_test_result.json"
NN_PREDICTIONS = "data/processed/nn_test_predictions.csv"
TEST_RESULTS = ["data/processed/test_result.json", NN_RESULT]
PATIENCE = 5
MAX_EPOCHS = 200
BATCH = 256

GRID = [{"units": u, "layers": l, "dropout": d, "lr": lr}
        for u in (16, 32) for l in (1, 2) for d in (0.0, 0.2) for lr in (1e-3, 3e-3)]


def make_scaler(train):
    raw = train[KEEP].astype(float).to_numpy()
    if (raw < 0).any():
        raise SystemExit("negative feature value; log1p is not valid for these features")
    return StandardScaler().fit(np.log1p(raw))


def transform(frame, scaler):
    return scaler.transform(np.log1p(frame[KEEP].astype(float).to_numpy()))


def targets(frame):
    return (frame["label"] == "spam").astype(float).to_numpy()


def build(cfg, n_in):
    layers = [tf.keras.Input(shape=(n_in,))]
    for _ in range(cfg["layers"]):
        layers.append(tf.keras.layers.Dense(cfg["units"], activation="relu"))
        if cfg["dropout"] > 0:
            layers.append(tf.keras.layers.Dropout(cfg["dropout"]))
    layers.append(tf.keras.layers.Dense(1, activation="sigmoid"))
    model = tf.keras.Sequential(layers)
    model.compile(optimizer=tf.keras.optimizers.Adam(cfg["lr"]), loss="binary_crossentropy")
    return model


def fit(train, val, cfg):
    tf.keras.utils.set_random_seed(0)
    scaler = make_scaler(train)
    x_tr, x_va = transform(train, scaler), transform(val, scaler)
    model = build(cfg, x_tr.shape[1])
    stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
    hist = model.fit(
        x_tr, targets(train), sample_weight=cell_weights(train, "cell"),
        validation_data=(x_va, targets(val)),
        epochs=MAX_EPOCHS, batch_size=BATCH, shuffle=True,
        callbacks=[stop], verbose=0)
    epochs_run = len(hist.history["loss"])
    best_epoch = int(np.argmin(hist.history["val_loss"])) + 1
    return model, scaler, epochs_run, best_epoch


def predict_labels(model, scaler, frame):
    p = model.predict(transform(frame, scaler), verbose=0).ravel()
    return np.where(p >= 0.5, "spam", "ham")


def tune():
    for path in TEST_RESULTS:
        if os.path.exists(path):
            raise SystemExit(f"{path} exists: test has been scored. Tuning is closed.")
    df = load()
    tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
    y_va = va["label"].to_numpy()

    rows, best = [], None
    print("== neural network grid, scored on validation (selection: spam F1)")
    for cfg in GRID:
        model, scaler, ran, best_ep = fit(tr, va, cfg)
        m = metrics(y_va, predict_labels(model, scaler, va))
        rows.append({**cfg, "epochs_run": ran, "best_epoch": best_ep,
                     **{f"val_{k}": round(float(v), 4) for k, v in m.items()}})
        print(f"{str(cfg):66} epochs {ran:3} best {best_ep:3}  acc {m['acc']:.3f}  "
              f"bal {m['bal_acc']:.3f}  spam P {m['spam_precision']:.3f} "
              f"R {m['spam_recall']:.3f} F1 {m['spam_f1']:.3f}")
        if best is None or m["spam_f1"] > best[0]:
            best = (m["spam_f1"], cfg)
        tf.keras.backend.clear_session()

    pd.DataFrame(rows).to_csv(NN_LOG, index=False)
    chosen = best[1]
    print(f"\nchosen: {chosen}  (val spam F1 {best[0]:.3f})")
    frozen = {
        "config": chosen,
        "selection_metric": "spam F1 on validation, fixed before the final run",
        "preprocessing": "log1p then StandardScaler fit on train only",
        "weighting": "cell",
        "early_stopping": {"monitor": "val_loss", "patience": PATIENCE,
                           "restore_best_weights": True,
                           "validation": "frozen validation split"},
        "max_epochs": MAX_EPOCHS, "batch_size": BATCH, "threshold": 0.5,
        "features": KEEP,
        "features_sha256": sha256("data/processed/features.csv"),
        "splits_sha256": sha256(SPLITS),
        "tensorflow_version": tf.__version__,
    }
    with open(NN_FROZEN, "w", encoding="utf-8") as f:
        json.dump(frozen, f, indent=2)
    print(f"wrote {NN_LOG} and {NN_FROZEN}")
    print("Test has not been opened for the neural network. Hold 'final' until clustering is tuned.")


def final():
    if os.path.exists(NN_RESULT):
        raise SystemExit(f"{NN_RESULT} exists. Do not rescore; report the existing result.")
    if not os.path.exists(NN_FROZEN):
        raise SystemExit("run tuning first: python src/nn_model.py tune")
    with open(NN_FROZEN, encoding="utf-8") as f:
        frozen = json.load(f)
    if sha256("data/processed/features.csv") != frozen["features_sha256"] \
            or sha256(SPLITS) != frozen["splits_sha256"]:
        raise SystemExit("features or splits changed since tuning. Re-tune and state this in the report.")

    df = load()
    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    te = df[df["split"] == "test"]
    y = te["label"].to_numpy()

    model, scaler, ran, best_ep = fit(tr, va, frozen["config"])
    pred = predict_labels(model, scaler, te)
    sa = (te["source"] == "spamassassin").to_numpy()

    by_source = {}
    for src in sorted(te["source"].unique()):
        m = (te["source"] == src).to_numpy()
        by_source[src] = {"n": int(m.sum()), "correct": float((pred[m] == y[m]).mean())}

    result = {
        "config": frozen["config"],
        "epochs_run": ran,
        "best_epoch": best_ep,
        "test_rows": int(len(te)),
        "test_counts": {k: int(v) for k, v in te["label"].value_counts().items()},
        "model": metrics(y, pred),
        "model_within_spamassassin": metrics(y[sa], pred[sa]),
        "model_by_source": by_source,
        "features_sha256": frozen["features_sha256"],
        "splits_sha256": frozen["splits_sha256"],
        "tensorflow_version": tf.__version__,
    }
    pd.DataFrame({"row_id": te["row_id"], "source": te["source"],
                  "label": y, "pred": pred}).to_csv(NN_PREDICTIONS, index=False)
    with open(NN_RESULT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))

    def line(name, m):
        print(f"{name:34} acc {m['acc']:.3f}  bal {m['bal_acc']:.3f}  "
              f"spam P {m['spam_precision']:.3f} R {m['spam_recall']:.3f} F1 {m['spam_f1']:.3f}")

    print(f"== NN TEST (scored once): {len(te)} rows, counts {result['test_counts']}")
    print(f"   epochs run {ran}, best epoch {best_ep}\n")
    line("model", result["model"])
    line("model, within SpamAssassin", result["model_within_spamassassin"])
    print("\nper source (accuracy):")
    for src, v in by_source.items():
        print(f"   {src:14} n={v['n']:5}  correct {v['correct']:.3f}")
    print(f"\nwrote {NN_RESULT}, {NN_PREDICTIONS}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("tune", "final"):
        raise SystemExit("usage: python src/nn_model.py tune | final")
    tune() if sys.argv[1] == "tune" else final()
