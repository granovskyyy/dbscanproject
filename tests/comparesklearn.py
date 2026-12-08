
import numpy as np
from sklearn.cluster import DBSCAN as SklearnDBSCAN
from sklearn.metrics import adjusted_rand_score

from algorithm.dbscan import DBSCAN
from data.data_loader import load_wholesale_data
from preprocessing.scaler import standardize


def count_clusters(labels):
    return len(set(labels) - {-1})


def count_noise(labels):
    return np.sum(labels == -1)


def compare():
    # Load and preprocess exactly the same data
    X = load_wholesale_data()
    X = standardize(X)

    eps_values = [0.6, 0.8, 1.0, 1.2]
    min_samples = 5

    print("\nDBSCAN comparison")
    print("-" * 85)
    print(
        f"{'eps':<8}"
        f"{'Our clusters':<16}"
        f"{'SK clusters':<16}"
        f"{'Our noise':<14}"
        f"{'SK noise':<14}"
        f"{'ARI':<10}"
    )
    print("-" * 85)

    for eps in eps_values:
        # Our implementation
        our_model = DBSCAN(
            eps=eps,
            min_samples=min_samples
        )
        our_labels = our_model.fit_predict(X)

        # Scikit-learn implementation
        sklearn_model = SklearnDBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric="euclidean"
        )
        sklearn_labels = sklearn_model.fit_predict(X)

        # Compare results
        ari = adjusted_rand_score(
            our_labels,
            sklearn_labels
        )

        print(
            f"{eps:<8.1f}"
            f"{count_clusters(our_labels):<16}"
            f"{count_clusters(sklearn_labels):<16}"
            f"{count_noise(our_labels):<14}"
            f"{count_noise(sklearn_labels):<14}"
            f"{ari:<10.4f}"
        )

    print("-" * 85)


if __name__ == "__main__":
    compare()
