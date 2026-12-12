"""Sarwar et al. (2001) replication: experiments S1, S2, S4 + a top-N example.

Default item-based configuration: adjusted cosine, k = 30, weighted sum of
positive similarities, norm = 'all', x = 0.8, seeds 1, 2, 3.
Exactly one switch is changed per experiment.

Run from the project root:
  python -m src.item_experiments          # all experiments
  python -m src.item_experiments S1       # only S1 (also: S2, S4, topn)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data_loader import load_ratings, DATA_DIR
from src.preprocessing import clean_ratings, split_ratings, create_rating_matrix
from src.evaluation import evaluate_predictions
from src.item_based import ItemKNN

SEEDS = [1, 2, 3]
ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"


# ---------- helpers ----------
def prepare_splits(ratings, train_ratio=0.8):
    """One (train matrix, test) pair per seed, built once and reused."""
    splits = {}
    for seed in SEEDS:
        train, test = split_ratings(ratings, train_ratio=train_ratio, seed=seed)
        splits[seed] = (create_rating_matrix(train), test)
    return splits


def summarize(results_df, by, name):
    summary = (results_df.groupby(by, sort=False)[["mae", "rmse", "coverage"]]
               .agg(["mean", "std"]))
    print(f"\n--- {name} ---")
    print(summary.round(4))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_DIR / f"{name}_results.csv", index=False)
    summary.to_csv(RESULTS_DIR / f"{name}_summary.csv")
    return summary


def save_fig(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


BIAS_FROM_MEAN_MAE = 0.7571   # H5 result on the same splits (results/baseline_summary.csv)


# ---------- S1: item similarity ----------
def run_s1(splits):
    # Paper/assignment variants use co-rated sums; "all norms" is our documented choice.
    variants = [
        ("Adjusted cosine (all norms)", dict(kind="adjusted_cosine", norm="all")),       # our default
        ("Adjusted cosine (co-rated)", dict(kind="adjusted_cosine", norm="corated")),    # paper, literal
        ("Pearson (co-rated)", dict(kind="pearson", norm="corated")),                    # paper / assignment
        ("Pearson (all norms)", dict(kind="pearson", norm="all")),                       # same choice as ours
        ("Cosine", dict(kind="cosine")),                                                 # plain cosine
    ]
    rows = []
    for seed, (R, test) in splits.items():
        actual = test["rating"].to_numpy()
        for name, params in variants:
            pred = ItemKNN(k=30, **params).fit(R).predict(test)
            rows.append({"seed": seed, "similarity": name,
                         **evaluate_predictions(actual, pred)})
    summary = summarize(pd.DataFrame(rows), "similarity", "S1_item_similarity")

    fig, ax = plt.subplots(figsize=(11, 5))
    names = [v[0] for v in variants]
    s = summary.reindex(names)
    bars = ax.bar([nm.replace(" (", "\n(") for nm in names], s[("mae", "mean")], yerr=s[("mae", "std")], capsize=5,
                  color=["seagreen", "darkseagreen", "orange", "navajowhite", "steelblue"])
    ax.bar_label(bars, fmt="%.4f", padding=8)
    ax.axhline(BIAS_FROM_MEAN_MAE, ls="--", color="gray", label="bias-from-mean")
    ax.set_ylim(0.6, max(1.0, s[("mae", "mean")].max() + 0.05))
    ax.set_ylabel("MAE")
    ax.set_title("S1 - Item similarity (k=30, x=0.8, 3 seeds)")
    ax.legend()
    save_fig(fig, "S1_item_similarity")


# ---------- S2: neighbourhood size k ----------
def run_s2(splits):
    ks = [10, 20, 30, 40, 50, 75, 100, 150, 200]
    rows = []
    for seed, (R, test) in splits.items():
        actual = test["rating"].to_numpy()
        model = ItemKNN().fit(R)                       # similarities once per seed
        for k in ks:
            rows.append({"seed": seed, "k": k,
                         **evaluate_predictions(actual, model.predict(test, k=k))})
    summary = summarize(pd.DataFrame(rows), "k", "S2_neighbourhood_size")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(ks, summary[("mae", "mean")], yerr=summary[("mae", "std")],
                marker="o", capsize=4, color="seagreen", label="item-based")
    ax.axhline(BIAS_FROM_MEAN_MAE, ls="--", color="gray", label="bias-from-mean")
    ax.set_xlabel("Neighbourhood size k")
    ax.set_ylabel("MAE")
    ax.set_title("S2 - Item neighbourhood size (adjusted cosine, x=0.8)")
    ax.legend()
    ax.grid(alpha=0.3)
    save_fig(fig, "S2_neighbourhood_size")


# ---------- S4: model size l ----------
def run_s4(splits):
    ls = [25, 50, 75, 100, 150, 200, None]
    rows = []
    for seed, (R, test) in splits.items():
        actual = test["rating"].to_numpy()
        model = ItemKNN().fit(R)
        for l in ls:
            pred = model.set_l(l).predict(test)
            rows.append({"seed": seed, "l": "all" if l is None else l,
                         **evaluate_predictions(actual, pred)})
    summary = summarize(pd.DataFrame(rows), "l", "S4_model_size")

    labels = [str(x) for x in summary.index]
    x = np.arange(len(labels))
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.errorbar(x, summary[("mae", "mean")], yerr=summary[("mae", "std")],
                 marker="o", capsize=4, color="seagreen", label="MAE")
    ax1.set_ylabel("MAE", color="seagreen")
    ax1.set_xticks(x, labels)
    ax1.set_xlabel("Model size l (most similar items kept per item)")
    ax2 = ax1.twinx()
    ax2.plot(x, summary[("coverage", "mean")], marker="s", ls="--",
             color="coral", label="coverage")
    ax2.set_ylabel("Coverage", color="coral")
    ax2.set_ylim(0, 1.05)
    ax1.set_title("S4 - Model size (adjusted cosine, k=30, x=0.8)")
    ax1.grid(alpha=0.3)
    save_fig(fig, "S4_model_size")


# ---------- Top-N example for one user ----------
def run_topn(splits, user_id=1, n=10):
    R, _ = splits[1]
    model = ItemKNN().fit(R)
    top = model.top_n(user_id, n)
    titles = pd.read_csv(DATA_DIR / "ml-100k" / "u.item", sep="|", header=None,
                         encoding="latin-1", usecols=[0, 1], names=["item_id", "title"])
    top = top.merge(titles, on="item_id", how="left")
    print(f"\n--- Top-{n} recommendations for user {user_id} (item-based, seed 1) ---")
    print(top.to_string(index=False))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    top.to_csv(RESULTS_DIR / f"topN_user{user_id}_item_based.csv", index=False)


EXPERIMENTS = {"S1": run_s1, "S2": run_s2, "S4": run_s4, "topn": run_topn}

if __name__ == "__main__":
    chosen = sys.argv[1:] or list(EXPERIMENTS)
    ratings = clean_ratings(load_ratings())
    splits = prepare_splits(ratings, train_ratio=0.8)
    for name in chosen:
        EXPERIMENTS[name](splits)
