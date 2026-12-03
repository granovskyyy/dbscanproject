import numpy as np

def standardize(X):
    X = np.log1p(X)

    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)

    std[std == 0] = 1

    return (X - mean) / std