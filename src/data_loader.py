import numpy as np
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split


def load_and_split_data(test_size=0.2, random_state=42):
    """
    Olivetti Faces dataset load karta hai, basic data quality checks karta hai,
    aur stratified train-test split return karta hai.
    """
    print("Olivetti Faces dataset load ho raha hai...")
    dataset = fetch_olivetti_faces(shuffle=True, random_state=random_state)
    X, y = dataset.data, dataset.target

    # Data quality checks
    num_samples, num_features = X.shape
    num_classes = len(np.unique(y))
    missing_values = np.isnan(X).sum()

    print(f"Total Samples: {num_samples}")
    print(f"Total Features (64x64 pixels): {num_features}")
    print(f"Total Classes (Unique People): {num_classes}")
    print(f"Missing Values: {missing_values}")

    # Stratified train-test split (data leakage rokne ke liye)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    print(f"Training Set Shape: {X_train.shape}")
    print(f"Testing Set Shape:  {X_test.shape}\n")

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    load_and_split_data()