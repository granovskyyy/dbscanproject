import numpy as np

from algorithm import DBSCAN
from data import load_wholesale_data
from preprocessing import standardize


# 1. Load dataset
X = load_wholesale_data()

# 2. Preprocessing
X = standardize(X)

# 3. DBSCAN
model = DBSCAN(eps=1.5, min_samples=5)
labels = model.fit_predict(X)

# 4. Results
clusters = set(labels) - {-1}
noise = list(labels).count(-1)

print("Dataset shape:", X.shape)
print("Number of clusters:", len(clusters))
print("Noise points:", noise)
print("Labels:", labels)
