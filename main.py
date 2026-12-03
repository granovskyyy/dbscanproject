import argparse
import math

import matplotlib.pyplot as plt
import numpy as np

from algorithm import DBSCAN
from data import load_wholesale_data
from preprocessing import standardize


DEFAULT_EPS_VALUES = (0.8, 1.0, 1.2, 1.5)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run DBSCAN for several eps values and compare the results."
    )
    parser.add_argument(
        "--eps",
        type=float,
        nargs="+",
        default=DEFAULT_EPS_VALUES,
        metavar="VALUE",
        help="one or more eps values to compare (default: 0.8 1.0 1.2 1.5)",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=5,
        help="minimum points in a neighborhood (default: 5)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="print the experiment summary without opening the 3D plots",
    )
    return parser.parse_args()


def run_experiments(X, eps_values, min_samples):
    results = []
    for eps in eps_values:
        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(X)
        cluster_count = len(set(labels) - {-1})
        noise_count = int(np.count_nonzero(labels == -1))
        results.append((eps, labels, cluster_count, noise_count))

    return results


def plot_experiments(X, results):
    if X.shape[1] < 3:
        raise ValueError("3D plots require at least three input features.")

    plot_count = len(results)
    columns = min(2, plot_count)
    rows = math.ceil(plot_count / columns)
    figure = plt.figure(figsize=(7 * columns, 5.5 * rows), constrained_layout=True)

    for index, (eps, labels, cluster_count, noise_count) in enumerate(results, start=1):
        axis = figure.add_subplot(rows, columns, index, projection="3d")
        noise_mask = labels == -1
        if np.any(noise_mask):
            axis.scatter(
                X[noise_mask, 0], X[noise_mask, 1], X[noise_mask, 2],
                color="lightgray", marker="x", s=28, label="Noise (-1)",
            )

        cluster_ids = sorted(set(labels) - {-1})
        colors = plt.get_cmap("tab20", max(len(cluster_ids), 1))
        for color_index, cluster_id in enumerate(cluster_ids):
            mask = labels == cluster_id
            axis.scatter(
                X[mask, 0], X[mask, 1], X[mask, 2],
                color=colors(color_index), s=28, label=f"Cluster {cluster_id}",
            )

        axis.set_title(
            f"eps={eps:g} | clusters={cluster_count} | noise={noise_count}"
        )
        axis.set_xlabel("Feature 1 (standardized)")
        axis.set_ylabel("Feature 2 (standardized)")
        axis.set_zlabel("Feature 3 (standardized)")
        if cluster_ids or np.any(noise_mask):
            axis.legend(loc="best", fontsize="small")

    figure.suptitle("DBSCAN comparison across eps values\n(3D view of first 3 features)")
    plt.show()


def main():
    args = parse_args()
    if args.min_samples < 1:
        raise SystemExit("--min-samples must be a positive integer")
    if not args.eps or any(not np.isfinite(eps) or eps <= 0 for eps in args.eps):
        raise SystemExit("Every --eps value must be a positive finite number")

    X = standardize(load_wholesale_data())
    results = run_experiments(X, args.eps, args.min_samples)

    print(f"Dataset shape: {X.shape}")
    print(f"min_samples: {args.min_samples}")
    print("\neps      clusters  noise")
    print("------------------------")
    for eps, _labels, cluster_count, noise_count in results:
        print(f"{eps:<8g} {cluster_count:<9} {noise_count}")

    if not args.no_plot:
        plot_experiments(X, results)


if __name__ == "__main__":
    main()
