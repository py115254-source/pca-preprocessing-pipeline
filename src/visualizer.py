import os
import numpy as np
import matplotlib.pyplot as plt


def plot_explained_variance(pca_model, save_path="results/pca_explained_variance.png"):
    """
    Har principal component ka individual aur cumulative explained variance
    plot karta hai aur image ko results folder mein save karta hai.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    explained_variance = pca_model.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)
    n_components = len(explained_variance)
    components = np.arange(1, n_components + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Individual explained variance
    ax1.bar(components, explained_variance * 100, color="#4C72B0", alpha=0.85)
    ax1.set_title("Individual Explained Variance per Principal Component")
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Explained Variance (%)")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    # Plot 2: Cumulative explained variance
    ax2.plot(components, cumulative_variance * 100, color="#DD8452", linewidth=2)
    ax2.axhline(y=95, color="red", linestyle="--", label="95% Variance Threshold")
    ax2.axvline(
        x=n_components,
        color="green",
        linestyle="--",
        label=f"{n_components} Components Retained",
    )
    ax2.set_title("Cumulative Explained Variance")
    ax2.set_xlabel("Number of Principal Components")
    ax2.set_ylabel("Cumulative Explained Variance (%)")
    ax2.legend(loc="lower right")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Explained variance graph save ho gaya: {save_path}")


def plot_pipeline_comparison(comparison_df, save_path="results/pipeline_comparison.png"):
    """
    Raw Features aur PCA Pipeline ki Test Accuracy aur Training Time ko
    bar charts ke through compare karta hai.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    labels = [
        "Raw Features\n(4096 features)",
        f"PCA (95% Var)\n({comparison_df.iloc[1]['Features Used']} components)",
    ]
    accuracies = comparison_df["Test Accuracy (%)"].values
    times = comparison_df["Training Time (sec)"].values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Plot 1: Test Accuracy comparison
    bars1 = ax1.bar(labels, accuracies, color=["#4C72B0", "#55A868"], width=0.5)
    ax1.set_title("Test Accuracy Comparison (%)")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            yval + 1.5,
            f"{yval:.2f}%",
            ha="center",
            fontweight="bold",
        )

    # Plot 2: Training Time comparison
    bars2 = ax2.bar(labels, times, color=["#4C72B0", "#55A868"], width=0.5)
    ax2.set_title("Training Time Comparison (Seconds)")
    ax2.set_ylabel("Time (sec)")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            yval + 0.02,
            f"{yval:.4f}s",
            ha="center",
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Pipeline comparison graph save ho gaya: {save_path}")
