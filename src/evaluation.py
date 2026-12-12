import numpy as np


def evaluate_predictions(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted shapes must match.")

    if len(actual) == 0 or not np.isfinite(actual).all():
        raise ValueError("Invalid actual ratings.")

    valid_mask = np.isfinite(predicted)

    n_total = len(actual)
    n_predicted = int(valid_mask.sum())

    coverage = n_predicted / n_total

    if n_predicted == 0:
        mae = np.nan
        rmse = np.nan
    else:
        errors = actual[valid_mask] - predicted[valid_mask]

        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors ** 2))

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "coverage": float(coverage),
        "n_total": n_total,
        "n_predicted": n_predicted
    }

if __name__ == "__main__":

    actual = [5, 3, 4, 2, 1]
    predicted = [4, 3, np.nan, 4, 1]

    results = evaluate_predictions(actual, predicted)

    for metric, value in results.items():
        print(f"{metric}: {value}")