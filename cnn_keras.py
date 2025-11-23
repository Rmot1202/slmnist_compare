import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    cohen_kappa_score,
)
from tensorflow import keras
from tensorflow.keras import layers


def load_csv(csv_path: str):
    df = pd.read_csv(csv_path)
    X = df.iloc[:, 1:].values.reshape(-1, 28, 28, 1).astype("float32") / 255.0
    y = df.iloc[:, 0].values
    return X, y


def make_label_lut(y):
    """
    Map original label IDs (e.g., 0,1,2,3,4,5,6,7,8,10,...) to a dense 0..n_classes-1 range.
    This is helpful if labels are not contiguous.
    """
    uniq = np.array(sorted(np.unique(y)))
    lut = {old: i for i, old in enumerate(uniq)}
    return lut, len(uniq)


def apply_lut(y, lut):
    return np.vectorize(lut.get)(y)


def build_cnn(input_shape=(28, 28, 1), n_classes: int = 24) -> keras.Model:
    """
    Compact CNN with mild on-the-fly data augmentation, batch norm, and dropout.
    """
    inp = keras.Input(shape=input_shape)

    # Light data augmentation: small rotations/translations (no flips)
    x = layers.RandomRotation(0.08)(inp)
    x = layers.RandomTranslation(0.05, 0.05)(x)

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(0.4)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)

    return keras.Model(inp, out)


def main(args: argparse.Namespace) -> None:
    # ---------- Load & preprocess ----------
    X, y_raw = load_csv(args.train_csv)
    lut, n_classes = make_label_lut(y_raw)
    y = apply_lut(y_raw, lut)

    # ---------- Stratified 5-fold CV ----------
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs, f1s, kappas = [], [], []

    for tr_idx, va_idx in skf.split(X, y):
        model = build_cnn(n_classes=n_classes)
        model.compile(
            optimizer=keras.optimizers.Adam(1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        callbacks = [
            keras.callbacks.EarlyStopping(
                patience=5, restore_best_weights=True, monitor="val_loss"
            ),
            keras.callbacks.ReduceLROnPlateau(
                patience=2, factor=0.5, monitor="val_loss"
            ),
        ]

        model.fit(
            X[tr_idx],
            y[tr_idx],
            validation_data=(X[va_idx], y[va_idx]),
            epochs=30,
            batch_size=128,
            verbose=0,
            callbacks=callbacks,
        )

        # Evaluate with macro-F1 and κ on the validation fold
        y_val_pred = np.argmax(model.predict(X[va_idx], verbose=0), axis=1)
        acc = accuracy_score(y[va_idx], y_val_pred)
        _, _, f1, _ = precision_recall_fscore_support(
            y[va_idx], y_val_pred, average="macro", zero_division=0
        )
        kappa = cohen_kappa_score(y[va_idx], y_val_pred)

        accs.append(acc)
        f1s.append(f1)
        kappas.append(kappa)

    print("=== CNN: Cross-Validation ===")
    print(f"CV Accuracy:   {np.mean(accs):.4f} ± {np.std(accs):.4f}")
    print(f"CV Macro-F1:   {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
    print(f"CV Cohen's κ : {np.mean(kappas):.4f} ± {np.std(kappas):.4f}")

    # ---------- Final training on full train set ----------
    model = build_cnn(n_classes=n_classes)
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        keras.callbacks.EarlyStopping(
            patience=6, restore_best_weights=True, monitor="val_loss"
        ),
        keras.callbacks.ReduceLROnPlateau(
            patience=2, factor=0.5, monitor="val_loss"
        ),
    ]

    # Use a small validation split purely for early stopping
    model.fit(
        X,
        y,
        validation_split=0.1,
        epochs=40,
        batch_size=128,
        verbose=0,
        callbacks=callbacks,
    )

    # ---------- Evaluate on held-out test set ----------
    Xt, yt_raw = load_csv(args.test_csv)
    yt = apply_lut(yt_raw, lut)

    y_test_pred_probs = model.predict(Xt, verbose=0)
    y_test_pred = np.argmax(y_test_pred_probs, axis=1)

    acc_t = accuracy_score(yt, y_test_pred)
    pr_t, rc_t, f1_t, _ = precision_recall_fscore_support(
        yt, y_test_pred, average="macro", zero_division=0
    )
    kappa_t = cohen_kappa_score(yt, y_test_pred)
    cm_t = confusion_matrix(yt, y_test_pred)

    # Also get Keras' loss/acc for completeness
    test_loss, test_acc = model.evaluate(Xt, yt, verbose=0)

    # ---------- Save metrics ----------
    np.savez(
        args.out_npz,
        acc_cv=np.array(accs),
        f1_cv=np.array(f1s),
        kappa_cv=np.array(kappas),
        acc_test=acc_t,
        f1_test=f1_t,
        kappa_test=kappa_t,
        cm_test=cm_t,
        keras_test_acc=test_acc,
        keras_test_loss=test_loss,
    )

    model.save(args.out_model)

    print("\n=== CNN: Test Set (Held-Out) ===")
    print(f"Test Accuracy: {acc_t:.4f}")
    print(f"Test Macro-P:  {pr_t:.4f}")
    print(f"Test Macro-R:  {rc_t:.4f}")
    print(f"Test Macro-F1: {f1_t:.4f}")
    print(f"Test Cohen's κ:{kappa_t:.4f}")
    print(f"Saved model → {args.out_model}")
    print(f"Saved metrics → {args.out_npz}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train_csv", required=True)
    p.add_argument("--test_csv", required=True)
    p.add_argument("--out_model", default="cnn_asl.keras")
    p.add_argument("--out_npz", default="cnn_results.npz")
    main(p.parse_args())
