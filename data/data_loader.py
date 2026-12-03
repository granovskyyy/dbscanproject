import numpy as np
from pathlib import Path


def load_wholesale_data():
    file_path = Path(__file__).parent / "raw_data" / "test_data.csv"

    data = np.genfromtxt(
        file_path,
        delimiter=",",
        skip_header=1
    )
    #Channel, Region categories are skipped
    X = data[:, 2:]

    return X