# DBSCAN from Scratch

An educational implementation of **DBSCAN (Density-Based Spatial Clustering of Applications with Noise)**. The clustering algorithm is implemented manually with NumPy and does not use scikit-learn, pandas, or SciPy.

## Features

- Configurable `eps` and `min_samples` parameters.
- Euclidean distance for neighborhood queries.
- `fit()` and `fit_predict()` methods; fitted labels are available as `labels_`.
- Noise is labeled `-1`; cluster IDs start at `0`.
- Input validation and unit tests using Python's standard-library `unittest`.
- A `main.py` experiment that runs DBSCAN for several `eps` values, prints a comparison, and displays a 3D plot for each run.

## Requirements and setup

- Python 3.9 or newer
- NumPy
- Matplotlib

Create a virtual environment from the project root and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate          # macOS/Linux
# On Windows PowerShell, use: .venv\Scripts\Activate.ps1
python -m pip install -r materials/requirements.txt
```

NumPy is used by DBSCAN and the data preprocessing. Matplotlib is used for the 3D plots. CSV loading, file paths, argument parsing, and tests use the Python standard library. No scikit-learn, pandas, or SciPy dependency is needed.

## Project structure

```text
.
├── algorithm/
│   ├── __init__.py
│   └── dbscan.py            # DBSCAN implementation
├── data/
│   ├── __init__.py
│   ├── data_loader.py       # loads the CSV with NumPy
│   └── raw_data/
│       └── test_data.csv    # Wholesale Customers dataset
├── preprocessing/
│   ├── __init__.py
│   └── scaler.py            # log1p and NumPy standardization
├── materials/
│   ├── DBSCAN_project_presentation_AGH.pdf
│   └── requirements.txt     # project dependencies
├── tests/
│   ├── __init__.py
│   ├── comparesklearn.py    # compares labels against scikit-learn
│   └── test_dbscan.py
├── main.py                  # eps experiments and 3D visualization
└── README.md
```

The project presentation is available as [`materials/DBSCAN_project_presentation_AGH.pdf`](materials/DBSCAN_project_presentation_AGH.pdf).

## Run the experiment

From the project root:

```bash
python main.py
```

By default, the script loads and preprocesses the dataset, runs DBSCAN with `min_samples=5` for `eps` values `0.8`, `1.0`, `1.2`, and `1.5`, and prints the number of clusters and noise points for each run. It then opens a Matplotlib window with one 3D scatter plot per `eps` value.

Clustering uses all six standardized spending features. The 3D plots show only the first three features, so they are a projection for visual inspection; they do not change the clustering calculation. Noise points are shown with gray `x` markers, and each cluster receives a separate color.

Choose your own `eps` values and `min_samples`:

```bash
python main.py --eps 0.6 0.8 1.0 1.2 --min-samples 5
```

To print the comparison without opening the plots:

```bash
python main.py --no-plot
```

`eps` depends on the data representation and its scale. The included values are starting points for this preprocessing, not guaranteed optimal settings. Compare cluster and noise counts and inspect the plots when choosing parameters.

## Preprocessing and dataset

The included CSV is the **Wholesale Customers** dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/292/wholesale%2Bcustomers). It has 440 records, with six numeric annual-spending features: `Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, and `Delicassen`.

The loader selects those six spending columns and skips `Channel` and `Region`. These are categorical codes, so their numeric encodings should not be treated as Euclidean measurements. The preprocessing applies `numpy.log1p` to the spending values and then standardizes each feature with its mean and standard deviation. This reduces skew and puts the six features on a comparable scale before clustering.

To replace the CSV, download the dataset from the UCI page and save it as `data/raw_data/test_data.csv`, preserving its header and column order.

## Run the tests

```bash
python -m unittest discover -s tests -v
```

The tests cover cluster and noise behavior, border points, returned labels, invalid parameters, and invalid input arrays.

## Compare with scikit-learn

`tests/comparesklearn.py` runs the same preprocessed data through this implementation and scikit-learn's DBSCAN for several `eps` values. It prints each implementation's cluster and noise counts, along with the Adjusted Rand Index (ARI) between their labels.

The comparison script requires scikit-learn, which is intentionally not included in `materials/requirements.txt` because the DBSCAN implementation does not depend on it. Install it separately if you want to run the comparison:

```bash
python -m pip install scikit-learn
python -m tests.comparesklearn
```

## Use DBSCAN directly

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
