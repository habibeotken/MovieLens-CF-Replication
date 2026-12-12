from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_ratings


FIGURES_DIR = Path(__file__).resolve().parents[1] / "figures"


def analyze_ratings(ratings):
    n_users = ratings["user_id"].nunique()
    n_items = ratings["item_id"].nunique()
    n_ratings = len(ratings)

    density = n_ratings / (n_users * n_items)
    sparsity = 1 - density

    ratings_per_user = ratings.groupby("user_id").size()
    ratings_per_item = ratings.groupby("item_id").size()

    print("\n--- Dataset Overview ---")
    print(f"Users: {n_users}")
    print(f"Movies: {n_items}")
    print(f"Ratings: {n_ratings}")
    print(f"Density: {density:.4%}")
    print(f"Sparsity: {sparsity:.4%}")

    print("\n--- Rating Distribution ---")
    print(ratings["rating"].value_counts().sort_index())

    print("\n--- Ratings per User ---")
    print(ratings_per_user.describe())

    print("\n--- Ratings per Movie ---")
    print(ratings_per_item.describe())

    print("\n--- Average Rating ---")
    print(ratings["rating"].mean())


def plot_distributions(ratings):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    sns.countplot(
        data=ratings,
        x="rating",
        ax=axes[0],
        color="steelblue"
    )
    axes[0].set_title("Rating Distribution")
    axes[0].set_xlabel("Rating")
    axes[0].set_ylabel("Count")

    sns.histplot(
        ratings.groupby("user_id").size(),
        bins=40,
        ax=axes[1],
        color="seagreen"
    )
    axes[1].set_title("Ratings per User")
    axes[1].set_xlabel("Number of Ratings")

    sns.histplot(
        ratings.groupby("item_id").size(),
        bins=40,
        ax=axes[2],
        color="coral"
    )
    axes[2].set_title("Ratings per Movie")
    axes[2].set_xlabel("Number of Ratings")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "rating_distributions.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


if __name__ == "__main__":
    ratings = load_ratings()

    analyze_ratings(ratings)
    plot_distributions(ratings)