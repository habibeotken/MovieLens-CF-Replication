import numpy as np

from src.data_loader import load_ratings
from src.preprocessing import clean_ratings, split_ratings
from src.evaluation import evaluate_predictions
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt


def predict_global_mean(train, test):
    global_mean = train["rating"].mean()

    return np.full(len(test), global_mean)


def predict_item_mean(train, test):
    item_means = train.groupby("item_id")["rating"].mean()

    return test["item_id"].map(item_means).to_numpy(dtype=float)


def predict_bias_from_mean(train, test):
    train = train.copy()

    user_means = train.groupby("user_id")["rating"].mean()

    train["user_mean"] = train["user_id"].map(user_means)

    train["deviation"] = train["rating"] - train["user_mean"]

    item_biases = train.groupby("item_id")["deviation"].mean()

    predictions = (
        test["user_id"].map(user_means)
        + test["item_id"].map(item_biases)
    ).to_numpy(dtype=float)

    return np.clip(predictions, 1, 5)

if __name__ == "__main__":
    ratings = clean_ratings(load_ratings())

    models = {
        "Global Mean": predict_global_mean,
        "Item Mean": predict_item_mean,
        "Bias-from-Mean": predict_bias_from_mean
    }

    results = []

    for seed in [1, 2, 3]:

        train, test = split_ratings(
            ratings,
            train_ratio=0.8,
            seed=seed
        )

        actual = test["rating"].to_numpy()

        for name, predict in models.items():

            predictions = predict(train, test)
            metrics = evaluate_predictions(
                actual,
                predictions
            )

            results.append({
                "seed": seed,
                "model": name,
                **metrics
            })

    results_df = pd.DataFrame(results)

    print("\n--- Baseline Results ---")
    print(results_df.to_string(index=False))

    summary = results_df.groupby("model")[
        ["mae", "rmse", "coverage"]
    ].agg(["mean", "std"])

    print("\n--- Baseline Summary ---")
    print(summary.round(6))

    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        results_dir / "baseline_results.csv",
        index=False
    )

    summary.to_csv(
        results_dir / "baseline_summary.csv"
    )

    figures_dir = Path(__file__).resolve().parents[1] / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    model_order = [
        "Global Mean",
        "Item Mean",
        "Bias-from-Mean"
    ]

    plot_summary = summary.reindex(model_order)

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        model_order,
        plot_summary[("mae", "mean")],
        yerr=plot_summary[("mae", "std")],
        capsize=5,
        color=["steelblue", "orange", "seagreen"]
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=10
    )

    ax.set_title("H5 - Baseline Comparison (3 Seeds)")
    ax.set_ylabel("Mean Absolute Error (MAE)")
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        figures_dir / "H5_baseline_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()