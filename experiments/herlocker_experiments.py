import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_ratings
from src.preprocessing import clean_ratings, split_ratings
from src.evaluation import evaluate_predictions
from src.user_based import predict_user_based

from src.preprocessing import create_rating_matrix

from src.user_based import (
    build_user_similarity_matrix,
    predict_from_matrix
)


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

SEEDS = [1, 2, 3]
TRAIN_RATIO = 0.8

DEFAULT_CONFIG = {
    "k": 30,
    "significance": True,
    "threshold": 50
}


def run_default_experiment(ratings):

    results = []

    for seed in SEEDS:

        print(f"\n--- Default Model | Seed {seed} ---")

        train, test = split_ratings(
            ratings,
            train_ratio=TRAIN_RATIO,
            seed=seed
        )

        start = time.perf_counter()

        predictions = predict_user_based(
            train,
            test,
            **DEFAULT_CONFIG
        )

        elapsed = time.perf_counter() - start

        metrics = evaluate_predictions(
            test["rating"].to_numpy(),
            predictions
        )

        results.append({
            "seed": seed,
            **metrics,
            "execution_time": elapsed
        })

        print(f"MAE: {metrics['mae']:.6f}")
        print(f"RMSE: {metrics['rmse']:.6f}")
        print(f"Coverage: {metrics['coverage']:.4%}")
        print(f"Execution time: {elapsed:.2f} seconds")

    results_df = pd.DataFrame(results)

    summary = results_df[
        ["mae", "rmse", "coverage", "execution_time"]
    ].agg(["mean", "std"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        RESULTS_DIR / "user_based_default_results.csv",
        index=False
    )

    summary.to_csv(
        RESULTS_DIR / "user_based_default_summary.csv"
    )

    print("\n--- Default Model Results ---")
    print(results_df.to_string(index=False))

    print("\n--- Default Model Summary ---")
    print(summary.round(6))

    return results_df, summary


def run_h1_experiment(ratings):

    results = []

    methods = ["pearson", "spearman", "cosine"]

    for seed in SEEDS:

        train, test = split_ratings(
            ratings,
            train_ratio=TRAIN_RATIO,
            seed=seed
        )

        actual = test["rating"].to_numpy()

        for method in methods:

            print(f"\n--- H1 | Seed {seed} | {method} ---")

            config = {
                **DEFAULT_CONFIG,
                "similarity": method
            }

            start = time.perf_counter()

            predictions = predict_user_based(
                train,
                test,
                **config
            )

            elapsed = time.perf_counter() - start

            metrics = evaluate_predictions(
                actual,
                predictions
            )

            results.append({
                "seed": seed,
                "similarity": method,
                **metrics,
                "execution_time": elapsed
            })

            print(f"MAE: {metrics['mae']:.6f}")
            print(f"RMSE: {metrics['rmse']:.6f}")
            print(f"Coverage: {metrics['coverage']:.4%}")
            print(f"Execution time: {elapsed:.2f} seconds")

    results_df = pd.DataFrame(results)

    summary = results_df.groupby("similarity")[
        ["mae", "rmse", "coverage", "execution_time"]
    ].agg(["mean", "std"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        RESULTS_DIR / "H1_similarity_results.csv",
        index=False
    )

    summary.to_csv(
        RESULTS_DIR / "H1_similarity_summary.csv"
    )

    print("\n--- H1 Results ---")
    print(results_df.to_string(index=False))

    print("\n--- H1 Summary ---")
    print(summary.round(6))

    return results_df, summary

def run_h2_experiment(ratings):

    # Reuse H1 results (significance weighting enabled)
    h1_results = pd.read_csv(
        RESULTS_DIR / "H1_similarity_results.csv"
    )

    h1_results["weighting"] = "n/50"

    results = h1_results.to_dict("records")

    methods = ["pearson", "spearman", "cosine"]

    for seed in SEEDS:

        train, test = split_ratings(
            ratings,
            train_ratio=TRAIN_RATIO,
            seed=seed
        )

        actual = test["rating"].to_numpy()

        for method in methods:

            print(
                f"\n--- H2 | Seed {seed} | "
                f"{method} | No Weighting ---"
            )

            config = {
                **DEFAULT_CONFIG,
                "similarity": method,
                "significance": False
            }

            start = time.perf_counter()

            predictions = predict_user_based(
                train,
                test,
                **config
            )

            elapsed = time.perf_counter() - start

            metrics = evaluate_predictions(
                actual,
                predictions
            )

            results.append({
                "seed": seed,
                "similarity": method,
                "weighting": "none",
                **metrics,
                "execution_time": elapsed
            })

            print(f"MAE: {metrics['mae']:.6f}")
            print(f"RMSE: {metrics['rmse']:.6f}")
            print(f"Coverage: {metrics['coverage']:.4%}")
            print(f"Execution time: {elapsed:.2f} seconds")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        ["similarity", "weighting", "seed"]
    )

    summary = results_df.groupby(
        ["similarity", "weighting"]
    )[
        ["mae", "rmse", "coverage", "execution_time"]
    ].agg(["mean", "std"])

    results_df.to_csv(
        RESULTS_DIR / "H2_weighting_results.csv",
        index=False
    )

    summary.to_csv(
        RESULTS_DIR / "H2_weighting_summary.csv"
    )

    print("\n--- H2 Results ---")
    print(results_df.to_string(index=False))

    print("\n--- H2 Summary ---")
    print(summary.round(6).to_string())

    return results_df, summary

def run_h3_experiment(ratings):

    results = []

    k_values = [5, 10, 20, 30, 50, 100, 200, None]

    threshold_values = [
        0.0, 0.1, 0.2, 0.3, 0.4, 0.5
    ]

    for seed in SEEDS:

        print(f"\n--- H3 | Seed {seed} ---")

        train, test = split_ratings(
            ratings,
            train_ratio=TRAIN_RATIO,
            seed=seed
        )

        actual = test["rating"].to_numpy()

        rating_matrix = create_rating_matrix(train)

        train_array = rating_matrix.to_numpy(dtype=float)

        user_means = rating_matrix.mean(axis=1).to_numpy()

        # Compute similarity matrix only once per seed
        similarities = build_user_similarity_matrix(
            rating_matrix,
            similarity="pearson",
            significance=True,
            threshold=50
        )

        print("Similarity matrix completed.")

        # Best-n experiments
        for k in k_values:

            label = "all" if k is None else str(k)

            predictions = predict_from_matrix(
                train_array,
                similarities,
                user_means,
                test,
                k=k,
                selection="best_n"
            )

            metrics = evaluate_predictions(
                actual,
                predictions
            )

            results.append({
                "seed": seed,
                "selection": "best_n",
                "parameter": label,
                **metrics
            })

            print(
                f"Best-n | k={label} | "
                f"MAE={metrics['mae']:.6f} | "
                f"Coverage={metrics['coverage']:.4%}"
            )

        # Threshold experiments
        for t in threshold_values:

            predictions = predict_from_matrix(
                train_array,
                similarities,
                user_means,
                test,
                selection="threshold",
                similarity_threshold=t
            )

            metrics = evaluate_predictions(
                actual,
                predictions
            )

            results.append({
                "seed": seed,
                "selection": "threshold",
                "parameter": str(t),
                **metrics
            })

            print(
                f"Threshold | t={t:.1f} | "
                f"MAE={metrics['mae']:.6f} | "
                f"Coverage={metrics['coverage']:.4%}"
            )

    results_df = pd.DataFrame(results)

    summary = results_df.groupby(
        ["selection", "parameter"],
        sort=False
    )[
        ["mae", "rmse", "coverage"]
    ].agg(["mean", "std"])

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        RESULTS_DIR / "H3_neighbors_results.csv",
        index=False
    )

    summary.to_csv(
        RESULTS_DIR / "H3_neighbors_summary.csv"
    )

    print("\n--- H3 Results ---")
    print(results_df.to_string(index=False))

    print("\n--- H3 Summary ---")
    print(summary.round(6).to_string())

    return results_df, summary

def run_h4_experiment(ratings, positive_only=False):

    results = []

    methods = ["none", "mean", "zscore"]

    for seed in SEEDS:

        print(f"\n--- H4 | Seed {seed} ---")

        train, test = split_ratings(
            ratings,
            train_ratio=TRAIN_RATIO,
            seed=seed
        )

        actual = test["rating"].to_numpy()

        rating_matrix = create_rating_matrix(train)

        train_array = rating_matrix.to_numpy(dtype=float)

        user_means = rating_matrix.mean(axis=1).to_numpy()

        user_stds = rating_matrix.std(
            axis=1,
            ddof=0
        ).to_numpy()

        # Compute similarity matrix once per seed
        similarities = build_user_similarity_matrix(
            rating_matrix,
            similarity="pearson",
            significance=True,
            threshold=50
        )
        if positive_only:
         similarities = np.maximum(similarities, 0.0)

        print("Similarity matrix completed.")

        for method in methods:

            predictions = predict_from_matrix(
                train_array,
                similarities,
                user_means,
                test,
                k=30,
                selection="best_n",
                normalization=method,
                user_stds=user_stds
            )

            metrics = evaluate_predictions(
                actual,
                predictions
            )

            results.append({
                "seed": seed,
                "normalization": method,
                **metrics
            })

            print(
                f"Normalization: {method} | "
                f"MAE={metrics['mae']:.6f} | "
                f"RMSE={metrics['rmse']:.6f} | "
                f"Coverage={metrics['coverage']:.4%}"
            )

    results_df = pd.DataFrame(results)

    summary = results_df.groupby(
        "normalization",
        sort=False
    )[
        ["mae", "rmse", "coverage"]
    ].agg(["mean", "std"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    suffix = "_positive" if positive_only else ""

    results_df.to_csv(
        RESULTS_DIR / f"H4_normalization{suffix}_results.csv",
        index=False
    )

    summary.to_csv(
        RESULTS_DIR / f"H4_normalization{suffix}_summary.csv"
    )

    print("\n--- H4 Results ---")
    print(results_df.to_string(index=False))

    print("\n--- H4 Summary ---")
    print(summary.round(6).to_string())

    return results_df, summary


if __name__ == "__main__":

    ratings = clean_ratings(load_ratings())

    run_h4_experiment(ratings, positive_only=True)