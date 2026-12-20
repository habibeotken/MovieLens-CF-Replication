from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"

def plot_h1():

    results = pd.read_csv(
        RESULTS_DIR / "H1_similarity_results.csv"
    )

    order = ["pearson", "spearman", "cosine"]

    summary = results.groupby("similarity")[
        ["mae", "rmse", "coverage", "execution_time"]
    ].agg(["mean", "std"]).reindex(order)

    labels = ["Pearson", "Spearman", "Raw Cosine"]
    colors = ["steelblue", "darkorange", "seagreen"]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    metrics = [
        ("mae", "MAE", "Lower is better"),
        ("rmse", "RMSE", "Lower is better"),
        ("coverage", "Coverage (%)", "Higher is better"),
        ("execution_time", "Execution Time (s)", "Lower is better")
    ]

    for ax, (metric, title, direction) in zip(
        axes.flat, metrics
    ):

        means = summary[(metric, "mean")].to_numpy()
        stds = summary[(metric, "std")].to_numpy()

        if metric == "coverage":
            means = means * 100
            stds = stds * 100

        for i in range(len(labels)):

            ax.errorbar(
                means[i],
                i,
                xerr=stds[i],
                fmt="o",
                markersize=9,
                capsize=5,
                elinewidth=2,
                color=colors[i]
            )

            value = (
                f"{means[i]:.2f}"
                if metric == "execution_time"
                else f"{means[i]:.4f}"
            )

            ax.annotate(
                value,
                (means[i], i),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                fontsize=10,
                fontweight="bold"
            )

        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=11)
        ax.invert_yaxis()

        lower = min(means - stds)
        upper = max(means + stds)
        padding = max((upper - lower) * 0.15, 1e-6)

        ax.set_xlim(lower - padding, upper + padding)
        ax.set_ylim(2.5, -0.7)

        ax.set_title(
            f"{title}\n({direction})",
            fontsize=12,
            fontweight="bold"
        )

        ax.set_xlabel(title)
        ax.grid(axis="x", alpha=0.3)
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)

    fig.suptitle(
        "H1 - User Similarity Comparison",
        fontsize=17,
        fontweight="bold"
    )

    fig.text(
        0.5, 0.02,
        "Mean ± standard deviation across 3 random seeds",
        ha="center",
        fontsize=11
    )

    plt.tight_layout(rect=[0, 0.05, 1, 0.94])

    plt.savefig(
        FIGURES_DIR / "H1_similarity_comparison_v2.png",
        dpi=300,
        bbox_inches="tight"
    )
    
    plt.close()

def plot_h2():

    results = pd.read_csv(
        RESULTS_DIR / "H2_weighting_results.csv",
        keep_default_na=False
    )

    summary = results.groupby(
        ["similarity", "weighting"]
    )[["mae", "rmse", "coverage"]].agg(["mean", "std"])

    methods = ["pearson", "spearman", "cosine"]
    labels = ["Pearson", "Spearman", "Raw Cosine"]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    metrics = [
        ("mae", "MAE"),
        ("rmse", "RMSE"),
        ("coverage", "Coverage (%)")
    ]

    for ax, (metric, title) in zip(axes, metrics):

        for i, method in enumerate(methods):

            without = summary.loc[
                (method, "none"), (metric, "mean")
            ]

            with_weight = summary.loc[
                (method, "n/50"), (metric, "mean")
            ]

            std_without = summary.loc[
                (method, "none"), (metric, "std")
            ]

            std_with = summary.loc[
                (method, "n/50"), (metric, "std")
            ]

            if metric == "coverage":
                without *= 100
                with_weight *= 100
                std_without *= 100
                std_with *= 100

            ax.plot(
                [without, with_weight],
                [i - 0.1, i + 0.1],
                color="gray",
                linewidth=1.5
            )

            ax.errorbar(
                without, i - 0.1,
                xerr=std_without,
                fmt="o",
                color="darkorange",
                capsize=4,
                markersize=7,
                label="No weighting" if i == 0 else None
            )

            ax.errorbar(
                with_weight, i + 0.1,
                xerr=std_with,
                fmt="o",
                color="steelblue",
                capsize=4,
                markersize=7,
                label="n/50 weighting" if i == 0 else None
            )

            ax.annotate(
                f"{without:.4f}",
                (without, i - 0.1),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=9
            )

            ax.annotate(
                f"{with_weight:.4f}",
                (with_weight, i + 0.1),
                xytext=(0, -14),
                textcoords="offset points",
                ha="center",
                fontsize=9
            )

        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_ylim(2.5, -0.5)

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(title)
        ax.grid(axis="x", alpha=0.3)

        ax.ticklabel_format(
            axis="x",
            style="plain",
            useOffset=False
        )

        ax.margins(x=0.18)

    handles, legend_labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.04)
    )

    fig.suptitle(
        "H2 - Effect of Significance Weighting",
        fontsize=16,
        fontweight="bold"
    )

    fig.text(
        0.5, 0.01,
        "Mean ± standard deviation across 3 random seeds",
        ha="center"
    )

    plt.tight_layout(rect=[0, 0.12, 1, 0.92])

    output_path = FIGURES_DIR / "H2_weighting_comparison.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Figure saved: {output_path}")

def plot_h3():

    results = pd.read_csv(
        RESULTS_DIR / "H3_neighbors_results.csv",
        dtype={"parameter": str}
    )

    best_n_order = [
        "5", "10", "20", "30",
        "50", "100", "200", "all"
    ]

    threshold_order = [
        "0.0", "0.1", "0.2",
        "0.3", "0.4", "0.5"
    ]

    best_n = (
        results[results["selection"] == "best_n"]
        .groupby("parameter")[["mae", "rmse", "coverage"]]
        .agg(["mean", "std"])
        .reindex(best_n_order)
    )

    threshold = (
        results[results["selection"] == "threshold"]
        .groupby("parameter")[["mae", "rmse", "coverage"]]
        .agg(["mean", "std"])
        .reindex(threshold_order)
    )

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # Best-n: MAE
    axes[0, 0].errorbar(
        best_n_order,
        best_n[("mae", "mean")],
        yerr=best_n[("mae", "std")],
        marker="o",
        color="steelblue",
        capsize=4,
        linewidth=2
    )

    axes[0, 0].axvline(
        x=3,
        color="gray",
        linestyle="--",
        label="Default k=30"
    )

    axes[0, 0].set_title("Best-n: Prediction Error")
    axes[0, 0].set_xlabel("Number of Neighbors (k)")
    axes[0, 0].set_ylabel("MAE")
    axes[0, 0].legend()

    # Best-n: Coverage
    axes[0, 1].errorbar(
        best_n_order,
        best_n[("coverage", "mean")] * 100,
        yerr=best_n[("coverage", "std")] * 100,
        marker="o",
        color="seagreen",
        capsize=4,
        linewidth=2
    )

    axes[0, 1].set_title("Best-n: Coverage")
    axes[0, 1].set_xlabel("Number of Neighbors (k)")
    axes[0, 1].set_ylabel("Coverage (%)")
    axes[0, 1].set_ylim(99.7, 100)

    # Threshold: MAE
    axes[1, 0].errorbar(
        threshold_order,
        threshold[("mae", "mean")],
        yerr=threshold[("mae", "std")],
        marker="o",
        color="darkorange",
        capsize=4,
        linewidth=2
    )

    axes[1, 0].set_title("Threshold: Prediction Error")
    axes[1, 0].set_xlabel("Similarity Threshold")
    axes[1, 0].set_ylabel("MAE")

    # Threshold: Coverage
    axes[1, 1].errorbar(
        threshold_order,
        threshold[("coverage", "mean")] * 100,
        yerr=threshold[("coverage", "std")] * 100,
        marker="o",
        color="firebrick",
        capsize=4,
        linewidth=2
    )

    axes[1, 1].set_title("Threshold: Coverage")
    axes[1, 1].set_xlabel("Similarity Threshold")
    axes[1, 1].set_ylabel("Coverage (%)")
    axes[1, 1].set_ylim(0, 105)

    for ax in axes.flat:
        ax.grid(alpha=0.25)
        ax.ticklabel_format(
            axis="y",
            style="plain",
            useOffset=False
        )

    fig.suptitle(
        "H3 - Neighbour Selection Comparison",
        fontsize=17,
        fontweight="bold"
    )

    fig.text(
        0.5, 0.02,
        "Mean ± standard deviation across 3 random seeds",
        ha="center",
        fontsize=11
    )

    plt.tight_layout(rect=[0, 0.05, 1, 0.94])

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        FIGURES_DIR / "H3_neighbors_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Figure saved: {output_path}")

def plot_h4():

    results = pd.read_csv(
        RESULTS_DIR / "H4_normalization_results.csv",
        keep_default_na=False
    )

    order = ["none", "mean", "zscore"]

    summary = results.groupby("normalization")[
        ["mae", "rmse", "coverage"]
    ].agg(["mean", "std"]).reindex(order)

    labels = [
        "None",
        "Deviation-from-Mean",
        "Z-score"
    ]

    colors = [
        "firebrick",
        "steelblue",
        "seagreen"
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # 1. Overall MAE comparison
    bars = axes[0].bar(
        labels,
        summary[("mae", "mean")],
        yerr=summary[("mae", "std")],
        color=colors,
        capsize=5
    )

    axes[0].bar_label(
        bars,
        fmt="%.4f",
        padding=10
    )

    axes[0].set_title("Overall MAE Comparison")
    axes[0].set_ylabel("MAE")
    axes[0].set_ylim(0, 1.25)

    # 2. Zoomed comparison
    for i, method in enumerate(["mean", "zscore"]):

        mean = summary.loc[method, ("mae", "mean")]
        std = summary.loc[method, ("mae", "std")]

        axes[1].errorbar(
            mean,
            i,
            xerr=std,
            fmt="o",
            markersize=9,
            capsize=5,
            color=colors[i + 1]
        )

        axes[1].annotate(
            f"{mean:.4f}",
            (mean, i),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontweight="bold"
        )

    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(
        ["Deviation-from-Mean", "Z-score"]
    )

    axes[1].set_ylim(1.5, -0.5)
    axes[1].set_title("Mean vs. Z-score (Zoomed)")
    axes[1].set_xlabel("MAE")

    # 3. Coverage comparison
    coverage = summary[("coverage", "mean")] * 100
    coverage_std = summary[("coverage", "std")] * 100

    bars = axes[2].bar(
        labels,
        coverage,
        yerr=coverage_std,
        color=colors,
        capsize=5
    )

    axes[2].bar_label(
        bars,
        fmt="%.4f",
        padding=8
    )

    axes[2].set_title("Coverage Comparison")
    axes[2].set_ylabel("Coverage (%)")
    axes[2].set_ylim(0, 110)

    for ax in axes:
        ax.grid(alpha=0.25)
        ax.tick_params(axis="x", labelsize=10)

    fig.suptitle(
        "H4 - Effect of Rating Normalization",
        fontsize=17,
        fontweight="bold"
    )

    fig.text(
        0.5, 0.02,
        "Mean ± standard deviation across 3 random seeds",
        ha="center",
        fontsize=11
    )

    plt.tight_layout(rect=[0, 0.06, 1, 0.93])

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        FIGURES_DIR / "H4_normalization_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Figure saved: {output_path}")

def plot_h4_comparison():

    import numpy as np

    old_results = pd.read_csv(
        RESULTS_DIR / "H4_normalization_results.csv"
    )

    new_results = pd.read_csv(
        RESULTS_DIR / "H4_normalization_positive_results.csv"
    )

    methods = ["none", "mean", "zscore"]

    labels = [
        "None",
        "Deviation-from-Mean",
        "Z-score"
    ]

    old_summary = old_results.groupby("normalization")[
        ["mae", "rmse", "coverage"]
    ].agg(["mean", "std"]).reindex(methods)

    new_summary = new_results.groupby("normalization")[
        ["mae", "rmse", "coverage"]
    ].agg(["mean", "std"]).reindex(methods)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    colors = ["steelblue", "darkorange"]
    x = np.arange(len(methods))
    width = 0.32

    # 1. Overall MAE comparison
    ax = axes[0, 0]

    for i, (summary, name) in enumerate([
        (old_summary, "Positive + Negative"),
        (new_summary, "Positive Only")
    ]):
        bars = ax.bar(
            x + (i - 0.5) * width,
            summary[("mae", "mean")],
            width,
            yerr=summary[("mae", "std")],
            capsize=4,
            color=colors[i],
            label=name
        )

        ax.bar_label(bars, fmt="%.4f", padding=5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Overall MAE Comparison")
    ax.set_ylabel("MAE")
    ax.set_ylim(0, 1.2)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # 2. Mean vs Z-score (zoomed)
    ax = axes[0, 1]

    y = np.arange(2)

    for i, (summary, name) in enumerate([
        (old_summary, "Positive + Negative"),
        (new_summary, "Positive Only")
    ]):
        selected = summary.loc[["mean", "zscore"]]

        ax.errorbar(
            selected[("mae", "mean")],
            y + (i - 0.5) * 0.18,
            xerr=selected[("mae", "std")],
            fmt="o",
            capsize=5,
            color=colors[i],
            label=name
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels[1:])
    ax.invert_yaxis()
    ax.set_title("Mean vs Z-score (Zoomed)")
    ax.set_xlabel("MAE")
    ax.legend()
    ax.grid(alpha=0.3)

    # 3. RMSE comparison
    ax = axes[1, 0]

    for i, (summary, name) in enumerate([
        (old_summary, "Positive + Negative"),
        (new_summary, "Positive Only")
    ]):
        bars = ax.bar(
            x + (i - 0.5) * width,
            summary[("rmse", "mean")],
            width,
            yerr=summary[("rmse", "std")],
            capsize=4,
            color=colors[i],
            label=name
        )

        ax.bar_label(bars, fmt="%.4f", padding=5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("RMSE Comparison")
    ax.set_ylabel("RMSE")
    ax.set_ylim(0, 1.6)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # 4. Coverage comparison
    ax = axes[1, 1]

    for i, (summary, name) in enumerate([
        (old_summary, "Positive + Negative"),
        (new_summary, "Positive Only")
    ]):
        ax.errorbar(
            x + (i - 0.5) * 0.12,
            summary[("coverage", "mean")] * 100,
            yerr=summary[("coverage", "std")] * 100,
            fmt="o",
            capsize=5,
            color=colors[i],
            label=name
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Coverage Comparison (Zoomed)")
    ax.set_ylabel("Coverage (%)")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.suptitle(
        "H4 - Effect of Normalization and Negative Similarities",
        fontsize=16,
        fontweight="bold"
    )

    fig.text(
        0.5, 0.02,
        "Mean ± standard deviation across 3 random seeds",
        ha="center"
    )

    plt.tight_layout(rect=[0, 0.05, 1, 0.94])

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        FIGURES_DIR / "H4_normalization_comparison_v2.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("H4 comparison figure saved successfully.")

if __name__ == "__main__":
    plot_h1()
    plot_h2()
    plot_h3()
    plot_h4()
    plot_h4_comparison()