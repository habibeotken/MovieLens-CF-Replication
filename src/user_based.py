import numpy as np
import time
from scipy.stats import rankdata
from src.evaluation import evaluate_predictions
from src.data_loader import load_ratings
from src.preprocessing import (
    clean_ratings,
    split_ratings,
    create_rating_matrix
)


def pearson_similarity(user_a, user_b):
    user_a = np.asarray(user_a, dtype=float)
    user_b = np.asarray(user_b, dtype=float)

    # Find co-rated items
    mask = np.isfinite(user_a) & np.isfinite(user_b)

    n_common = int(mask.sum())

    # At least two common ratings are required
    if n_common < 2:
        return 0.0, n_common

    a = user_a[mask]
    b = user_b[mask]

    # Mean centering
    a_centered = a - a.mean()
    b_centered = b - b.mean()

    numerator = np.dot(a_centered, b_centered)

    denominator = (
        np.linalg.norm(a_centered)
        * np.linalg.norm(b_centered)
    )

    if denominator == 0:
        return 0.0, n_common

    similarity = numerator / denominator

    return float(np.clip(similarity, -1, 1)), n_common

def spearman_similarity(user_a, user_b):
    user_a = np.asarray(user_a, dtype=float)
    user_b = np.asarray(user_b, dtype=float)

    mask = np.isfinite(user_a) & np.isfinite(user_b)

    n_common = int(mask.sum())

    if n_common < 2:
        return 0.0, n_common

    a = user_a[mask]
    b = user_b[mask]

    a_ranks = rankdata(a, method="average")
    b_ranks = rankdata(b, method="average")

    return pearson_similarity(a_ranks, b_ranks)

def cosine_similarity(user_a, user_b):
    user_a = np.asarray(user_a, dtype=float)
    user_b = np.asarray(user_b, dtype=float)

    mask = np.isfinite(user_a) & np.isfinite(user_b)

    n_common = int(mask.sum())

    if n_common == 0:
        return 0.0, n_common

    numerator = np.dot(
        user_a[mask],
        user_b[mask]
    )

    denominator = (
        np.linalg.norm(user_a[np.isfinite(user_a)])
        * np.linalg.norm(user_b[np.isfinite(user_b)])
    )

    if denominator == 0:
        return 0.0, n_common

    similarity = numerator / denominator

    return float(np.clip(similarity, 0, 1)), n_common


def apply_significance_weighting(
    similarity,
    n_common,
    threshold=50
):
    if threshold <= 0:
        raise ValueError("Threshold must be positive.")

    weight = min(n_common / threshold, 1.0)

    return similarity * weight

def build_user_similarity_matrix(
    rating_matrix,
    significance=True,
    threshold=50,
    similarity="pearson"
):
    similarity_functions = {
        "pearson": pearson_similarity,
        "spearman": spearman_similarity,
        "cosine": cosine_similarity
    }

    if similarity not in similarity_functions:
        raise ValueError(
            f"Unknown similarity method: {similarity}"
        )

    similarity_func = similarity_functions[similarity]

    ratings = rating_matrix.to_numpy(dtype=float)

    n_users = ratings.shape[0]

    similarities = np.zeros(
        (n_users, n_users),
        dtype=float
    )

    for i in range(n_users):

        for j in range(i + 1, n_users):

            score, n_common = similarity_func(
                ratings[i],
                ratings[j]
            )

            if significance:
                score = apply_significance_weighting(
                    score,
                    n_common,
                    threshold
                )

            similarities[i, j] = score
            similarities[j, i] = score

    return similarities

##komsu secme fonsiyonu
def select_neighbors(
    ratings,
    similarities,
    user_idx,
    item_idx,
    k=30,
    selection="best_n",
    similarity_threshold=0.0
):
    if selection not in ["best_n", "threshold"]:
        raise ValueError("Unknown selection method.")

    if selection == "best_n" and k is not None and k <= 0:
        raise ValueError("k must be positive.")

    if not 0 <= similarity_threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    weights = similarities[user_idx]

    item_ratings = ratings[:, item_idx]

    valid_mask = (
        np.isfinite(item_ratings)
        & np.isfinite(weights)
        & (weights != 0)
    )

    valid_mask[user_idx] = False

    candidates = np.flatnonzero(valid_mask)

    if len(candidates) == 0:
        return np.array([], dtype=int)

    # Threshold selection
    if selection == "threshold":

        selected = (
            np.abs(weights[candidates])
            > similarity_threshold
        )

        return candidates[selected]

    # Best-n selection
    sorted_indices = np.argsort(
        -np.abs(weights[candidates]),
        kind="stable"
    )

    # All eligible neighbors
    if k is None:
        return candidates[sorted_indices]

    return candidates[sorted_indices[:k]]

def predict_rating(
    ratings,
    similarities,
    user_means,
    user_idx,
    item_idx,
    k=30,
    selection="best_n",
    similarity_threshold=0.0,
    normalization="mean",
    user_stds=None
):
    if normalization not in ["none", "mean", "zscore"]:
        raise ValueError("Unknown normalization method.")

    if not np.isfinite(user_means[user_idx]):
        return np.nan

    neighbors = select_neighbors(
        ratings,
        similarities,
        user_idx,
        item_idx,
        k=k,
        selection=selection,
        similarity_threshold=similarity_threshold
    )

    if len(neighbors) == 0:
        return np.nan

    # Z-score requires valid standard deviations
    if normalization == "zscore":

        if user_stds is None:
            raise ValueError("User standard deviations are required.")

        if not np.isfinite(user_stds[user_idx]):
            return np.nan

        if user_stds[user_idx] <= 0:
            return np.nan

        valid_std = (
            np.isfinite(user_stds[neighbors])
            & (user_stds[neighbors] > 0)
        )

        neighbors = neighbors[valid_std]

        if len(neighbors) == 0:
            return np.nan

    weights = similarities[user_idx, neighbors]

    neighbor_ratings = ratings[neighbors, item_idx]

    denominator = np.sum(np.abs(weights))

    if denominator == 0:
        return np.nan

    # No normalization
    if normalization == "none":

        prediction = (
            np.dot(weights, neighbor_ratings)
            / denominator
        )

    # Deviation-from-mean
    elif normalization == "mean":

        deviations = (
            neighbor_ratings
            - user_means[neighbors]
        )

        prediction = (
            user_means[user_idx]
            + np.dot(weights, deviations) / denominator
        )

    # Z-score normalization
    else:

        z_scores = (
            neighbor_ratings
            - user_means[neighbors]
        ) / user_stds[neighbors]

        prediction = (
            user_means[user_idx]
            + user_stds[user_idx]
            * np.dot(weights, z_scores) / denominator
        )

    return float(np.clip(prediction, 1, 5))

def predict_from_matrix(
    ratings,
    similarities,
    user_means,
    test,
    k=30,
    selection="best_n",
    similarity_threshold=0.0,
    normalization="mean",
    user_stds=None
):
    predictions = np.full(len(test), np.nan)

    for idx, row in enumerate(test.itertuples(index=False)):

        user_idx = int(row.user_id) - 1
        item_idx = int(row.item_id) - 1

        predictions[idx] = predict_rating(
            ratings,
            similarities,
            user_means,
            user_idx,
            item_idx,
            k=k,
            selection=selection,
            similarity_threshold=similarity_threshold,
            normalization=normalization,
            user_stds=user_stds
        )

    return predictions

def predict_user_based(
    train,
    test,
    k=30,
    significance=True,
    threshold=50,
    similarity="pearson",
    selection="best_n",
    similarity_threshold=0.0,
    normalization="mean"
):
    rating_matrix = create_rating_matrix(train)

    ratings = rating_matrix.to_numpy(dtype=float)

    user_means = rating_matrix.mean(axis=1).to_numpy()

    user_stds = rating_matrix.std(
        axis=1,
        ddof=0
    ).to_numpy()

    similarities = build_user_similarity_matrix(
        rating_matrix,
        significance=significance,
        threshold=threshold,
        similarity=similarity
    )

    return predict_from_matrix(
        ratings,
        similarities,
        user_means,
        test,
        k=k,
        selection=selection,
        similarity_threshold=similarity_threshold,
        normalization=normalization,
        user_stds=user_stds
    )
if __name__ == "__main__":

    ratings = clean_ratings(load_ratings())

    train, test = split_ratings(
        ratings,
        train_ratio=0.8,
        seed=1
    )

    print("\n--- Default User-Based kNN ---")

    start = time.perf_counter()

    predictions = predict_user_based(
        train,
        test,
        k=30,
        significance=True,
        threshold=50
    )

    elapsed = time.perf_counter() - start

    actual = test["rating"].to_numpy()

    metrics = evaluate_predictions(
        actual,
        predictions
    )

    print(f"MAE: {metrics['mae']:.6f}")
    print(f"RMSE: {metrics['rmse']:.6f}")
    print(f"Coverage: {metrics['coverage']:.4%}")

    print("Total test ratings:", metrics["n_total"])
    print("Predicted ratings:", metrics["n_predicted"])

    print(f"Execution time: {elapsed:.2f} seconds")

    failed = test.loc[~np.isfinite(predictions)].copy()

    unseen_items = ~failed["item_id"].isin(train["item_id"])
    unseen_users = ~failed["user_id"].isin(train["user_id"])

    print("\n--- Coverage Analysis ---")
    print("Total failed predictions:", len(failed))
    print("Unseen items:", unseen_items.sum())
    print("Unseen users:", unseen_users.sum())

    print(
        "Other failures:",
        (~unseen_items & ~unseen_users).sum()
    )