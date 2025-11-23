import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    cohen_kappa_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import cv2


# HOG parameters tuned for 28x28 images
def hog_28x28(img: np.ndarray) -> np.ndarray:
    """
    Compute a HOG descriptor for a single 28x28 grayscale image in [0,1].

    Parameters
    ----------
    img : np.ndarray
        Image of shape (28, 28), float32 in [0, 1].

    Returns
    -------
    np.ndarray
        1D HOG feature vector.
    """
    winSize = (28, 28)
    blockSize = (14, 14)
    blockStride = (7, 7)
    cellSize = (7, 7)
    nbins = 9

    hog = cv2.HOGDescriptor(winSize, blockSize, blockStride, cellSize, nbins)
    uint8_img = (img * 255).astype("uint8")
    return hog.compute(uint8_img).flatten()


def load_csv(csv_path: str):
    df = pd.read_csv(csv_path)
    # First column is label, remaining 784 columns are pixels
    X = df.iloc[:, 1:].values.reshape(-1, 28, 28).astype("float32") / 255.0
    y = df.iloc[:, 0].values
    return X, y


def main(args: argparse.Namespace) -> None:
    # ---------- Load & preprocess train ----------
    X, y = load_csv(args.train_csv)

    # Extract HOG features once
    Xhog = np.vstack([hog_28x28(im) for im in X])
    scaler = StandardScaler()
    Xhog = scaler.fit_transform(Xhog)

    # ---------- Stratified 5-fold CV ----------
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs, f1s, kappas = [], [], []

    for tr_idx, va_idx in skf.split(Xhog, y):
        X_tr, X_va = Xhog[tr_idx], Xhog[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        # Simple but strong RBF SVM; could be extended with a C/γ grid-search
        clf = SVC(kernel="rbf", C=10.0, gamma="scale")
        clf.fit(X_tr, y_tr)

        y_pred = clf.predict(X_va)
        acc = accuracy_score(y_va, y_pred)
        _, _, f1, _ = precision_recall_fscore_support(
            y_va, y_pred, average="macro", zero_division=0
        )
        kappa = cohen_kappa_score(y_va, y_pred)

        accs.append(acc)
        f1s.append(f1)
        kappas.append(kappa)

    print("=== HOG + SVM: Cross-Validation ===")
    print(f"CV Accuracy:   {np.mean(accs):.4f} ± {np.std(accs):.4f}")
    print(f"CV Macro-F1:   {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
    print(f"CV Cohen's κ : {np.mean(kappas):.4f} ± {np.std(kappas):.4f}")

    # ---------- Train on full train set & evaluate on test ----------
    Xt, yt = load_csv(args.test_csv)
    Xhog_t = scaler.transform(np.vstack([hog_28x28(im) for im in Xt]))

    final_clf = SVC(kernel="rbf", C=10.0, gamma="scale")
    final_clf.fit(Xhog, y)

    y_pred_t = final_clf.predict(Xhog_t)
    acc_t = accuracy_score(yt, y_pred_t)
    pr_t, rc_t, f1_t, _ = precision_recall_fscore_support(
        yt, y_pred_t, average="macro", zero_division=0
    )
    kappa_t = cohen_kappa_score(yt, y_pred_t)
    cm_t = confusion_matrix(yt, y_pred_t)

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
    )

    print("\n=== HOG + SVM: Test Set (Held-Out) ===")
    print(f"Test Accuracy: {acc_t:.4f}")
    print(f"Test Macro-P:  {pr_t:.4f}")
    print(f"Test Macro-R:  {rc_t:.4f}")
    print(f"Test Macro-F1: {f1_t:.4f}")
    print(f"Test Cohen's κ:{kappa_t:.4f}")
    print(f"Saved metrics → {args.out_npz}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train_csv", required=True)
    p.add_argument("--test_csv", required=True)
    p.add_argument("--out_npz", default="hog_svm_results.npz")
    main(p.parse_args())
