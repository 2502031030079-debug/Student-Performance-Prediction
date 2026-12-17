"""
Train, evaluate and save the models from the command line.

Run:  python train.py
Prints the full model comparison and saves a new version to models/.
"""
import pandas as pd

from core.data import load_dataset
from core.ml import save_bundle, train


def main() -> None:
    df = load_dataset()
    bundle = train(df)
    meta = save_bundle(bundle)
    pd.set_option("display.width", 160)
    print(f"Dataset: {len(df)} students | train {bundle['n_train']} | test {bundle['n_test']}\n")
    print("Regression models (predict final score):")
    print(bundle["reg_table"].round(3).to_string(index=False))
    print(f"-> selected: {bundle['best_reg']}\n")
    print("Classification models (predict Pass/Fail):")
    print(bundle["cls_table"].round(3).to_string(index=False))
    print(f"-> selected: {bundle['best_cls']}\n")
    print("Confusion matrix [Pass, Fail]:\n", bundle["confusion"])
    print("\nFeature importance (Random Forest):")
    print(bundle["importance"].round(3).to_string())
    print(f"\nSaved model version {meta['version']} to models/")


if __name__ == "__main__":
    main()
