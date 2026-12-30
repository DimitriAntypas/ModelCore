"""Verified download and parsing for public academic benchmark datasets."""
from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATASETS = {
    "bankruptcy": {
        "url": "https://archive.ics.uci.edu/static/public/572/taiwanese+bankruptcy+prediction.zip",
        "filename": "data.csv",
        "sha256": None,  # Record the actual source digest; pin after independent verification.
        "doi": "https://doi.org/10.24432/C5004D",
    },
    "credit": {
        "url": "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip",
        "filename": "default of credit card clients.xls",
        "sha256": "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933",
        "doi": "https://doi.org/10.24432/C55S3H",
    },
    "estate": {
        "url": "https://archive.ics.uci.edu/static/public/477/real+estate+valuation+data+set.zip",
        "filename": "Real estate valuation data set.xlsx",
        "sha256": "597d72fcc6c0539e6035a033ddb387db48fff3fb1f3c98fee31fe081c64a9059",
        "doi": "https://doi.org/10.24432/C5J30W",
    },
}


def checksum(raw):
    return hashlib.sha256(raw).hexdigest()


def require_dataset(name, data_dir=ROOT/"data", download=False):
    info = DATASETS[name]
    path = Path(data_dir)/info["filename"]
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} missing. Run python datasets.py to download official sources.")
        with urlopen(info["url"], timeout=90) as response:
            archive = response.read()
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            payload = zf.read(info["filename"])
        if info["sha256"] is not None and checksum(payload) != info["sha256"]:
            raise ValueError(f"{name}: source file checksum changed; inspect upstream data.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    if info["sha256"] is not None and checksum(path.read_bytes()) != info["sha256"]:
        raise ValueError(f"{name}: source spreadsheet SHA-256 differs from recorded version")
    return path


def load_bankruptcy(data_dir=ROOT/"data", download=False):
    """Historical corporate distress labels and financial indicators."""
    frame = pd.read_csv(require_dataset("bankruptcy", data_dir, download))
    frame.columns = frame.columns.str.strip()
    target = "Bankrupt?"
    if frame.shape != (6819, 96) or target not in frame:
        raise ValueError("Unexpected bankruptcy dataset schema")
    if set(frame[target].unique()) != {0, 1} or frame[target].sum() != 220:
        raise ValueError("Unexpected bankruptcy class labels")
    features = frame.drop(columns=[target])
    return features.to_numpy(dtype=float), frame[target].to_numpy(dtype=int), features.columns.tolist()


def load_credit(data_dir=ROOT/"data", download=False):
    frame = pd.read_excel(require_dataset("credit", data_dir, download), header=1)
    target = "default payment next month"
    # Exclude record ID and the demographic fields. This is not a fairness guarantee.
    dropped = ["ID", "SEX", "EDUCATION", "MARRIAGE", "AGE", target]
    X = frame.drop(columns=dropped)
    y = frame[target].to_numpy(dtype=int)
    assert X.shape == (30000, 19) and set(np.unique(y)) == {0, 1}
    return X.to_numpy(dtype=float), y, X.columns.tolist()


def load_estate(data_dir=ROOT/"data", download=False):
    frame = pd.read_excel(require_dataset("estate", data_dir, download))
    month = np.round(frame["X1 transaction date"].to_numpy(dtype=float)*12).astype(int)
    target = frame["Y house price of unit area"].to_numpy(dtype=float)
    features = frame[["X2 house age", "X3 distance to the nearest MRT station",
                      "X4 number of convenience stores", "X5 latitude", "X6 longitude"]].copy()
    # Deterministic feature transform, no learned parameters or outcome information.
    features["X3 distance to the nearest MRT station"] = np.log1p(features["X3 distance to the nearest MRT station"])
    features = features.rename(columns={"X3 distance to the nearest MRT station": "log(1 + MRT distance)"})
    assert features.shape == (414, 5)
    return features.to_numpy(dtype=float), target, month, features.columns.tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT/"data")
    args = parser.parse_args()
    for name in DATASETS:
        print(require_dataset(name, args.data_dir, download=True))
