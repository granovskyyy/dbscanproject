# DBSCAN from Scratch

A small educational implementation of **DBSCAN (Density-Based Spatial Clustering of Applications with Noise)** written in Python. The clustering algorithm is implemented manually with NumPy; it does not use scikit-learn, pandas, or SciPy.

## Features

- DBSCAN with configurable `eps` and `min_samples` parameters.
- Euclidean distance for neighborhood queries.
- `fit()` and `fit_predict()` methods, with fitted labels available as `labels_`.
- Noise points labeled `-1`; cluster IDs start at `0`.
- Input and parameter validation, including checks for empty arrays and non-finite values.
- Unit tests built with Python's standard-library `unittest` module.

## Requirements

- Python 3.9 or newer
- NumPy
- Matplotlib (listed as a project dependency for visualization work)

The DBSCAN implementation itself uses NumPy. CSV loading, file paths, timing, and tests can be handled with Python's standard library. The project does not require scikit-learn, pandas, or SciPy.

## Setup

From the project root, create and activate a virtual environment:

```bash
python -m venv .venv
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the listed dependencies:

```bash
python -m pip install -r requirements.txt
```

## Project structure

```text
.
├── algorithm/
│   ├── __init__.py
│   └── dbscan.py          # DBSCAN implementation
├── tests/
│   ├── __init__.py
│   └── test_dbscan.py     # unit tests
├── main.py                # runnable example using a small in-memory dataset
├── requirements.txt
└── README.md
```

## Run the example

Run the demonstration from the project root:

```bash
python main.py
```

The current example clusters a small, hard-coded two-dimensional dataset and prints each point's label, the number of clusters, and the number of noise points. Its `eps` and `min_samples` values are starting points for that example only.

You can also use the class in your own Python code:

```python
import numpy as np
from algorithm import DBSCAN

X = np.array([
    [1.0, 1.0],
    [1.1, 1.0],
    [0.9, 1.0],
    [5.0, 5.0],
    [5.1, 5.0],
    [5.0, 4.9],
])

model = DBSCAN(eps=0.3, min_samples=2)
labels = model.fit_predict(X)
print(labels)
```

Each label corresponds to one row of `X`. A label of `-1` means the point was classified as noise.

## Run the tests

From the project root:

```bash
python -m unittest discover -s tests -v
```

The test suite covers cluster and noise behavior, border points, returned labels, invalid parameters, and invalid input arrays.

## Trying the algorithm with a real dataset

A suitable dataset for experimentation is **Wholesale Customers** from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/292/wholesale%2Bcustomers). It contains 440 customer records and six numeric annual-spending features: `Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, and `Delicassen`. The CSV is available from the dataset page under **Download**. Save it as:

```text
data/raw/wholesale_customers.csv
```

The repository currently contains the in-memory example in `main.py`; a CSV loader and dataset-specific run flow are not yet included. To use this dataset, load the six spending columns and pass the resulting numeric matrix to `DBSCAN`. Exclude `Channel` and `Region`: they are categorical codes, so Euclidean distance between their numeric encodings would not represent a meaningful distance.

### Preprocessing suggestion

The spending columns have very different ranges and are skewed. A useful experiment is:

1. Apply `numpy.log1p` to the six non-negative spending columns.
2. Standardize each transformed feature with NumPy, using its mean and standard deviation.
3. Run DBSCAN on the resulting matrix and inspect the cluster and noise labels.

Preprocessing changes the scale and geometry of the data, so DBSCAN parameters must be selected for the exact representation being used.

## Choosing `eps` and `min_samples`

- `eps` is the maximum distance for two points to be neighbors.
- `min_samples` is the minimum number of points in an `eps`-neighborhood for a point to be a core point. The point itself is included in its neighborhood by this implementation.

There is no universal `eps`: it depends on feature units, preprocessing, and the dataset. Values shown in the examples are only starting points. Try several parameter values and inspect how the number of clusters and noise points changes.
