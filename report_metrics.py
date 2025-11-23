import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def main(args: argparse.Namespace) -> None:
    hog = np.load(args.hog_npz, allow_pickle=True)
    cnn = np.load(args.cnn_npz, allow_pickle=True)

    print("=== HOG + SVM ===")
    print(f"CV Acc:    {hog['acc_cv'].mean():.4f} ± {hog['acc_cv'].std():.4f}")
    print(f"CV F1:     {hog['f1_cv'].mean():.4f} ± {hog['f1_cv'].std():.4f}")
    print(f"CV Kappa:  {hog['kappa_cv'].mean():.4f} ± {hog['kappa_cv'].std():.4f}")
    print(
        f"Test Acc:  {hog['acc_test']:.4f} | "
        f"Test F1: {hog['f1_test']:.4f} | "
        f"Test κ: {hog['kappa_test']:.4f}"
    )

    print("\n=== CNN ===")
    print(f"CV Acc:    {cnn['acc_cv'].mean():.4f} ± {cnn['acc_cv'].std():.4f}")
    print(f"CV F1:     {cnn['f1_cv'].mean():.4f} ± {cnn['f1_cv'].std():.4f}")
    print(f"CV Kappa:  {cnn['kappa_cv'].mean():.4f} ± {cnn['kappa_cv'].std():.4f}")
    print(
        f"Test Acc:  {cnn['acc_test']:.4f} | "
        f"Test F1: {cnn['f1_test']:.4f} | "
        f"Test κ: {cnn['kappa_test']:.4f}"
    )

    # Optional: compare Keras' own test accuracy as a sanity check
    if "keras_test_acc" in cnn:
        print(f"(Keras test acc: {cnn['keras_test_acc']:.4f})")

    # Visualize the held-out confusion matrix for HOG+SVM
    cm_t = hog["cm_test"]
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_t, annot=False, fmt="d")
    plt.title("HOG+SVM Confusion Matrix (Test)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig("hog_svm_confusion_matrix.png", dpi=150)
    print("Saved hog_svm_confusion_matrix.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--hog_npz", default="hog_svm_results.npz")
    p.add_argument("--cnn_npz", default="cnn_results.npz")
    main(p.parse_args())
