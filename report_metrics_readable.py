#!/usr/bin/env python3
import argparse
import numpy as np

def summarize(tag, d):
    print(f"=== {tag} ===")
    print("Available keys:", d.files)
    print()

    files = set(d.files)

    # Helper: print CV stats if the arrays exist
    if "acc_cv" in files:
        acc_cv = d["acc_cv"]
        print(f"CV Acc:    {acc_cv.mean():.4f} ± {acc_cv.std():.4f}")
    if "f1_cv" in files:
        f1_cv = d["f1_cv"]
        print(f"CV F1:     {f1_cv.mean():.4f} ± {f1_cv.std():.4f}")
    if "kappa_cv" in files:
        kappa_cv = d["kappa_cv"]
        print(f"CV Kappa:  {kappa_cv.mean():.4f} ± {kappa_cv.std():.4f}")

    # Test metrics
    if "acc_test" in files:
        print(f"Test Acc:  {d['acc_test']:.4f}")
    if "f1_test" in files:
        print(f"Test F1:   {d['f1_test']:.4f}")
    if "kappa_test" in files:
        print(f"Test κ:    {d['kappa_test']:.4f}")

    print()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hog_npz", default="hog_svm_results.npz")
    p.add_argument("--cnn_npz", default="cnn_results.npz")
    args = p.parse_args()

    hog = np.load(args.hog_npz, allow_pickle=True)
    cnn = np.load(args.cnn_npz, allow_pickle=True)

    summarize("HOG + SVM", hog)
    summarize("CNN", cnn)

if __name__ == "__main__":
    main()
