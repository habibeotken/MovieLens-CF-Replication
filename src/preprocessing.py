from src.data_loader import load_ratings
import numpy as np

def clean_ratings(ratings):
    ratings = ratings.copy()

    print("\n--- Data Quality Checks ---")

    missing = ratings.isna().sum()
    duplicates = ratings.duplicated().sum()

    duplicate_pairs = ratings.duplicated(
        subset=["user_id", "item_id"]
    ).sum()

    invalid_ratings = (~ratings["rating"].isin([1, 2, 3, 4, 5])).sum()

    invalid_ids = (
        (ratings["user_id"] <= 0) |
        (ratings["item_id"] <= 0)
    ).sum()

    print("\nMissing values:")
    print(missing)

    print("\nDuplicate rows:", duplicates)
    print("Duplicate user-item pairs:", duplicate_pairs)
    print("Invalid ratings:", invalid_ratings)
    print("Invalid IDs:", invalid_ids)

    if (
        missing.sum() > 0
        or duplicates > 0
        or duplicate_pairs > 0
        or invalid_ratings > 0
        or invalid_ids > 0
    ):
        raise ValueError("Data quality issues detected.")

    print("\nData quality checks passed.")
    print("Final dataset shape:", ratings.shape)

    return ratings

def split_ratings(ratings, train_ratio=0.8, seed=1):

    if not 0 < train_ratio < 1:
        raise ValueError("Train ratio must be between 0 and 1.")

    rng = np.random.default_rng(seed)

    indices = rng.permutation(len(ratings))

    split_index = int(len(ratings) * train_ratio)

    train_indices = indices[:split_index]
    test_indices = indices[split_index:]

    train = ratings.iloc[train_indices].reset_index(drop=True)
    test = ratings.iloc[test_indices].reset_index(drop=True)

    return train, test

def create_rating_matrix(train, n_users=943, n_items=1682):

    matrix = train.pivot(
        index="user_id",
        columns="item_id",
        values="rating"
    )

    matrix = matrix.reindex(
        index=range(1, n_users + 1),
        columns=range(1, n_items + 1)
    )

    return matrix

if __name__ == "__main__":
    ratings = load_ratings()
    cleaned_ratings = clean_ratings(ratings)

    for seed in [1, 2, 3]:

        train, test = split_ratings(
            cleaned_ratings,
            train_ratio=0.8,
            seed=seed
        )

        print(f"\n--- Seed {seed} ---")
        print("Train shape:", train.shape)
        print("Test shape:", test.shape)

        overlap = train.merge(
            test,
            on=["user_id", "item_id"]
        )

        print("Train-test overlap:", len(overlap))

        assert len(train) + len(test) == len(cleaned_ratings)
        assert len(overlap) == 0
        train, test = split_ratings(
        cleaned_ratings,
        train_ratio=0.8,
        seed=1
    )

    matrix = create_rating_matrix(train)

    print("\n--- Rating Matrix ---")
    print(matrix.iloc[:10, :10])

    print("\nMatrix shape:", matrix.shape)
    print("Observed ratings:", matrix.notna().sum().sum())
    print("Missing ratings:", matrix.isna().sum().sum())

    sparsity = matrix.isna().sum().sum() / matrix.size

    print(f"Train matrix sparsity: {sparsity:.4%}")

    assert matrix.shape == (943, 1682)
    assert matrix.notna().sum().sum() == len(train)