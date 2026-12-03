import os
import pandas as pd
from src.data_loader import load_and_split_data
from src.pipelines import (
    build_raw_pipeline,
    build_pca_pipeline,
    train_and_evaluate,
)
from src.visualizer import (
    plot_explained_variance,
    plot_pipeline_comparison,
)


def main():
    print("=" * 60)
    print("  PCA PREPROCESSING PIPELINE & CLASSIFIER COMPARISON")
    print("=" * 60 + "\n")

    # Step 1: Dataset load aur split karein
    X_train, X_test, y_train, y_test = load_and_split_data(
        test_size=0.2, random_state=42
    )

    # Step 2: Dono pipelines create karein
    raw_pipeline = build_raw_pipeline(random_state=42)
    pca_pipeline = build_pca_pipeline(variance_threshold=0.95, random_state=42)

    # Step 3 & 4: Train, evaluate aur compare karein
    raw_result, _, _ = train_and_evaluate(
        raw_pipeline,
        X_train,
        X_test,
        y_train,
        y_test,
        "Raw Features + LogisticRegression",
    )
    pca_result, fitted_pca_pipeline, _ = train_and_evaluate(
        pca_pipeline,
        X_train,
        X_test,
        y_train,
        y_test,
        "PCA (95% Variance) + LogisticRegression",
    )

    # Results table banayein aur print karein
    comparison_df = pd.DataFrame([raw_result, pca_result])
    print("=" * 75)
    print("                    PIPELINE PERFORMANCE COMPARISON")
    print("=" * 75)
    print(comparison_df.to_string(index=False))
    print("=" * 75 + "\n")

    # Dimensionality reduction calculate karein
    raw_features = raw_result["Features Used"]
    pca_features = pca_result["Features Used"]
    reduction_pct = ((raw_features - pca_features) / raw_features) * 100
    print(
        f"Dimensionality Reduction: {raw_features} -> {pca_features} features "
        f"({reduction_pct:.2f}% reduction with 95% variance retained)\n"
    )

    # Results CSV mein save karein
    os.makedirs("results", exist_ok=True)
    csv_path = "results/pipeline_comparison.csv"
    comparison_df.to_csv(csv_path, index=False)
    print(f"Comparison table save ho gayi: {csv_path}")

    # Step 5: Visualizations generate aur save karein
    pca_model = fitted_pca_pipeline.named_steps["pca"]
    plot_explained_variance(
        pca_model, save_path="results/pca_explained_variance.png"
    )
    plot_pipeline_comparison(
        comparison_df, save_path="results/pipeline_comparison.png"
    )

    print("\nProject execution successfully complete ho gaya!")


if __name__ == "__main__":
    main()
