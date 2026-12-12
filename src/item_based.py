"""Item-based kNN (Sarwar, Karypis, Konstan & Riedl, WWW 2001) — tunable engine.

Uses the shared project code:
  - split_ratings / create_rating_matrix  (src.preprocessing)
  - evaluate_predictions                  (src.evaluation)

Conventions (same as the rest of the project):
  - columns: user_id, item_id, rating (ids are 1-indexed)
  - rating matrix: 943 x 1682, unrated cells = NaN (never 0)
  - predictions: one value per test row, NaN where no prediction is possible
    -> evaluate_predictions() turns the NaNs into coverage

Switches (one per experiment):
  kind : 'adjusted_cosine' (default) | 'cosine' | 'pearson'          -> S1
  k    : neighbourhood size (default 30)                              -> S2
  l    : model size, keep only the l most similar items per item      -> S4
  norm : 'all' (default) = norms over all raters of each item
         'corated'       = norms only over co-rating users (paper's formula read
                           literally). Chosen on a VALIDATION split (src.item_validation):
                           MAE 0.7356 for 'all' vs 0.7761 for 'corated'.

Run the sanity check from the project root:
  python -m src.item_based
"""
import numpy as np
import pandas as pd


# ---------- 1. Similarity matrix (n_items x n_items) ----------
def item_similarity(R, kind="adjusted_cosine", norm="all"):
    """R: (n_users x n_items) numpy array with NaN for unrated cells."""
    M = (~np.isnan(R)).astype(float)                     # 1 = rated
    with np.errstate(invalid="ignore", divide="ignore"):
        if kind == "cosine":
            X = np.nan_to_num(R)                         # raw ratings, unrated = 0
            norm = "all"                                 # plain cosine of item vectors
        elif kind == "adjusted_cosine":
            user_mean = np.nanmean(R, axis=1)            # subtract the USER's mean
            X = np.nan_to_num(R - user_mean[:, None])
        elif kind == "pearson":
            item_mean = np.nanmean(R, axis=0)            # subtract the ITEM's mean
            X = np.nan_to_num(R - item_mean[None, :])
        else:
            raise ValueError(f"Unknown similarity kind: {kind}")

        num = X.T @ X                                    # sum over co-rating users
        if norm == "all":
            n = np.sqrt(np.diag(num))
            den = np.outer(n, n)
        elif norm == "corated":
            A = (X ** 2).T @ M                           # A[i,j] = sum_{u rated i and j} x_ui^2
            den = np.sqrt(A * A.T)
        else:
            raise ValueError(f"Unknown norm: {norm}")
        S = np.where(den > 0, num / den, 0.0)

    np.fill_diagonal(S, 0.0)                             # an item is not its own neighbour
    return S


# ---------- 2. Model size l (S4) ----------
def keep_top_l(S, l):
    """For every target item (row) keep only its l most similar items."""
    if l is None or l >= S.shape[1]:
        return S
    top = np.argpartition(-S, l - 1, axis=1)[:, :l]
    rows = np.arange(S.shape[0])[:, None]
    S_l = np.zeros_like(S)
    S_l[rows, top] = S[rows, top]
    return S_l


# ---------- 3. Prediction: weighted sum over positive similarities ----------
def predict(R, S, test, k=30):
    """For each (user, item) in test: take the k items the user rated that are
    most similar to the target item (positive similarities only) and return the
    similarity-weighted average of the user's ratings on them."""
    users = test["user_id"].to_numpy() - 1
    items = test["item_id"].to_numpy() - 1
    pred = np.full(len(test), np.nan)

    order = np.argsort(users, kind="stable")             # one user at a time
    bounds = np.flatnonzero(np.diff(users[order])) + 1
    for idx in np.split(order, bounds):
        u = users[idx[0]]
        rated = np.flatnonzero(~np.isnan(R[u]))          # items the user rated in train
        if rated.size == 0:
            continue
        r = R[u, rated]
        W = S[np.ix_(items[idx], rated)]                 # sim(target, rated item)
        W = np.where(W > 0, W, 0.0)                      # positive similarities only
        if k is not None and k < rated.size:
            top = np.argpartition(-W, k - 1, axis=1)[:, :k]
            W = np.take_along_axis(W, top, axis=1)
            rr = r[top]
        else:
            rr = np.broadcast_to(r, W.shape)
        den = W.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            pred[idx] = np.where(den > 0, (W * rr).sum(axis=1) / den, np.nan)
    return pred


# ---------- 4. Convenience wrapper ----------
class ItemKNN:
    def __init__(self, kind="adjusted_cosine", k=30, l=None, norm="all"):
        self.kind, self.k, self.l, self.norm = kind, k, l, norm

    def fit(self, rating_matrix):
        """rating_matrix: output of create_rating_matrix (DataFrame) or a numpy array."""
        if isinstance(rating_matrix, pd.DataFrame):
            rating_matrix = rating_matrix.to_numpy(dtype=float)
        self.R = rating_matrix
        self.S_full = item_similarity(self.R, self.kind, self.norm)   # expensive: once
        self.S = keep_top_l(self.S_full, self.l)
        return self

    def set_l(self, l):
        """S4: change model size without recomputing similarities."""
        self.l = l
        self.S = keep_top_l(self.S_full, l)
        return self

    def predict(self, test, k=None):
        """S2: pass k here to change neighbourhood size without refitting."""
        return predict(self.R, self.S, test, self.k if k is None else k)

    def top_n(self, user_id, n=10):
        """Top-N recommendations for one user among the films they have not rated."""
        unrated = np.flatnonzero(np.isnan(self.R[user_id - 1])) + 1
        cand = pd.DataFrame({"user_id": user_id, "item_id": unrated})
        cand["predicted_rating"] = self.predict(cand)
        return (cand.dropna()
                    .sort_values("predicted_rating", ascending=False)
                    .head(n)
                    .reset_index(drop=True))


# ---------- Sanity check: defaults on x = 0.8, three seeds ----------
if __name__ == "__main__":
    from pathlib import Path

    from src.data_loader import load_ratings
    from src.preprocessing import clean_ratings, split_ratings, create_rating_matrix
    from src.evaluation import evaluate_predictions

    ratings = clean_ratings(load_ratings())

    results = []
    for seed in [1, 2, 3]:
        train, test = split_ratings(ratings, train_ratio=0.8, seed=seed)
        R = create_rating_matrix(train)
        actual = test["rating"].to_numpy()

        for norm in ["corated", "all"]:
            model = ItemKNN(kind="adjusted_cosine", k=30, norm=norm).fit(R)
            metrics = evaluate_predictions(actual, model.predict(test))
            results.append({"seed": seed, "norm": norm, **metrics})
            print(f"seed={seed} norm={norm:8s} "
                  f"MAE={metrics['mae']:.4f} RMSE={metrics['rmse']:.4f} "
                  f"coverage={metrics['coverage']:.4f}")

    results_df = pd.DataFrame(results)
    summary = results_df.groupby("norm")[["mae", "rmse", "coverage"]].agg(["mean", "std"])
    print("\n--- Item-based sanity check (adjusted cosine, k=30, x=0.8) ---")
    print(summary.round(4))
    print("Expected MAE: roughly 0.72-0.75 (bias-from-mean is 0.7571)")

    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(results_dir / "item_sanity_results.csv", index=False)
