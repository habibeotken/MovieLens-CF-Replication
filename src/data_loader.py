from pathlib import Path
from urllib.request import urlopen
import ssl
import certifi
import zipfile

import pandas as pd


DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def download_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    dataset_path = DATA_DIR / "ml-100k"
    ratings_path = dataset_path / "u.data"

    if not ratings_path.exists():
        zip_path = DATA_DIR / "ml-100k.zip"

        print("Downloading MovieLens-100K...")
        context = ssl.create_default_context(cafile=certifi.where())

        with urlopen(DATA_URL, context=context) as response:
           zip_path.write_bytes(response.read())

        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(DATA_DIR)

        zip_path.unlink()

        print("Download completed.")

    return dataset_path


def load_ratings():
    dataset_path = download_dataset()

    ratings = pd.read_csv(
        dataset_path / "u.data",
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"]
    )

    return ratings


if __name__ == "__main__":
    ratings = load_ratings()

    print("\nFirst 5 ratings:")
    print(ratings.head())

    print("\nDataset shape:", ratings.shape)
    print("Number of users:", ratings["user_id"].nunique())
    print("Number of movies:", ratings["item_id"].nunique())