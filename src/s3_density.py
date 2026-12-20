"""S3 (Sarwar et al. 2001): item-based vs user-based across data density.

For every training share x and every seed:
  split -> train (x) / test (1 - x)          same split_ratings, same seeds for all models
  item-based : adjusted cosine, k=30, norm='all'          (src.item_based)
  user-based : Pearson, n/50, best-30, deviation-from-mean (src.user_based)
  baseline   : bias-from-mean                              (src.baselines)
Only x changes; every model keeps its default configuration.

Run from the project root:
  python -m src.s3_density
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data_loader import load_ratings
from src.preprocessing import clean_ratings, split_ratings, create_rating_matrix
from src.evaluation import evaluate_predictions
from src.item_based import ItemKNN
from src.user_based import predict_user_based
from src.baselines import predict_bias_from_mean

TRAIN_RATIOS = [0.2, 0.3, 0.5, 0.8, 0.9]
SEEDS = [1, 2, 3]
ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"


def predict_item(train, test):
    return ItemKNN().fit(create_rating_matrix(train)).predict(test)


def predict_user(train, test):
    return predict_user_based(train, test, k=30, significance=True, threshold=50)


MODELS = {
    "Item-based": predict_item,
    "User-based": predict_user,
    "Bias-from-mean": predict_bias_from_mean,
}


def run_s3(ratings):
    rows = []
    for x in TRAIN_RATIOS:
        for seed in SEEDS:
            train, test = split_ratings(ratings, train_ratio=x, seed=seed)
            actual = test["rating"].to_numpy()
            for name, predict in MODELS.items():
                start = time.perf_counter()
                pred = predict(train, test)
                elapsed = time.perf_counter() - start
                m = evaluate_predictions(actual, pred)
                rows.append({"train_ratio": x, "seed": seed, "model": name,
                             **m, "execution_time": elapsed})
                print(f"x={x:.1f} seed={seed} {name:15s} "
                      f"MAE={m['mae']:.4f} coverage={m['coverage']:.4f} "
                      f"({elapsed:.1f}s)")
    return pd.DataFrame(rows)


def save_and_plot(results_df):
    summary = (results_df.groupby(["train_ratio", "model"], sort=False)
               [["mae", "rmse", "coverage"]].agg(["mean", "std"]))
    print("\n--- S3 Summary ---")
    print(summary.round(4).to_string())

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_DIR / "S3_density_results.csv", index=False)
    summary.to_csv(RESULTS_DIR / "S3_density_summary.csv")

    colors = {"Item-based": "seagreen", "User-based": "steelblue",
              "Bias-from-mean": "gray"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for name in MODELS:
        s = summary.xs(name, level="model")
        ls = "--" if name == "Bias-from-mean" else "-"
        ax1.errorbar(s.index, s[("mae", "mean")], yerr=s[("mae", "std")],
                     marker="o", capsize=4, ls=ls, color=colors[name], label=name)
        ax2.plot(s.index, s[("coverage", "mean")], marker="o", ls=ls,
                 color=colors[name], label=name)
    ax1.set_xlabel("Training share x")
    ax1.set_ylabel("MAE")
    ax1.set_title("S3 - MAE across data density (3 seeds)")
    ax1.set_xticks(TRAIN_RATIOS)
    ax1.grid(alpha=0.3)
    ax1.legend()
    ax2.set_xlabel("Training share x")
    ax2.set_ylabel("Coverage")
    ax2.set_title("S3 - Coverage across data density")
    ax2.set_xticks(TRAIN_RATIOS)
    ax2.grid(alpha=0.3)
    ax2.legend()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "S3_density.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ratings = clean_ratings(load_ratings())
    save_and_plot(run_s3(ratings))
