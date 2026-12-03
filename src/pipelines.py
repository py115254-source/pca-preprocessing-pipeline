import time
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report


def build_raw_pipeline(random_state=42):
    """
    Pipeline 1: Raw features ko scale karke seedha LogisticRegression par fit karta hai.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000, random_state=random_state)),
    ])


def build_pca_pipeline(variance_threshold=0.95, random_state=42):
    """
    Pipeline 2: Scaling ke baad PCA lagata hai (95% variance retain karne ke liye)
    aur phir LogisticRegression fit karta hai.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=variance_threshold, random_state=random_state)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=random_state)),
    ])


def train_and_evaluate(pipeline, X_train, X_test, y_train, y_test, name):
    """
    Pipeline ko train karta hai, training time measure karta hai,
    aur test accuracy calculate karta hai.
    """
    start_time = time.perf_counter()
    pipeline.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time

    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # Check karein ki pipeline mein PCA hai ya nahi
    if "pca" in pipeline.named_steps:
        n_features = pipeline.named_steps["pca"].n_components_
    else:
        n_features = X_train.shape[1]

    result = {
        "Pipeline": name,
        "Features Used": n_features,
        "Test Accuracy (%)": round(accuracy * 100, 2),
        "Training Time (sec)": round(training_time, 4),
    }

    return result, pipeline, y_pred


if __name__ == "__main__":
    # Quick test run
    from data_loader import load_and_split_data

    X_train, X_test, y_train, y_test = load_and_split_data()

    raw_pipe = build_raw_pipeline()
    pca_pipe = build_pca_pipeline(variance_threshold=0.95)

    raw_result, _, _ = train_and_evaluate(
        raw_pipe, X_train, X_test, y_train, y_test, "Raw Features + LogisticRegression"
    )
    pca_result, _, _ = train_and_evaluate(
        pca_pipe, X_train, X_test, y_train, y_test, "PCA (95% Variance) + LogisticRegression"
    )

    comparison_df = pd.DataFrame([raw_result, pca_result])
    print("=== Pipeline Comparison Results ===")
    print(comparison_df.to_string(index=False))