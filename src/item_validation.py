"""Choose the adjusted-cosine norm variant on a VALIDATION split (never on test).

For every seed:
  ratings -> train (80%) / test (20%)            # test is NOT used here
  train   -> sub-train (80%) / validation (20%)  # same split function, same seed
Both norm variants are fitted on sub-train and scored on validation.

Run from the project root:
  python -m src.item_validation
"""
from pathlib import Path

import pandas as pd

from src.data_loader import load_ratings
from src.preprocessing import clean_ratings, split_ratings, create_rating_matrix
from src.evaluation import evaluate_predictions
from src.item_based import ItemKNN

SEEDS = [1, 2, 3]

if __name__ == "__main__":
    ratings = clean_ratings(load_ratings())

    rows = []
    for seed in SEEDS:
        train, _test = split_ratings(ratings, train_ratio=0.8, seed=seed)
        sub_train, val = split_ratings(train, train_ratio=0.8, seed=seed)
        R = create_rating_matrix(sub_train)
        actual = val["rating"].to_numpy()

        for norm in ["corated", "all"]:
            pred = ItemKNN(kind="adjusted_cosine", k=30, norm=norm).fit(R).predict(val)
            rows.append({"seed": seed, "norm": norm,
                         **evaluate_predictions(actual, pred)})

    results_df = pd.DataFrame(rows)
    summary = results_df.groupby("norm")[["mae", "rmse", "coverage"]].agg(["mean", "std"])
    print("\n--- Norm selection on validation split (adjusted cosine, k=30) ---")
    print(summary.round(4))
    best = summary[("mae", "mean")].idxmin()
    print(f"\nChosen norm (lowest validation MAE): {best}")

    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(results_dir / "item_norm_validation_results.csv", index=False)
    summary.to_csv(results_dir / "item_norm_validation_summary.csv")
