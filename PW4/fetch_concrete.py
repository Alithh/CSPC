"""PW4 - download the UCI Concrete Compressive Strength dataset (Yeh, 1998)
and save it, with short column names, to data/concrete.csv.

This is the only script that needs the internet. sessionA.py starts from the
saved CSV, so Snakemake can rerun Session A without downloading again.
"""
import os

import pandas as pd

NAMES = ["cement", "slag", "ash", "water", "superplastic",
         "coarse_agg", "fine_agg", "age"]

# Exact copy of the same UCI file, used only if the UCI server cannot be reached.
MIRROR = ("https://raw.githubusercontent.com/stedy/"
          "Machine-Learning-with-R-datasets/master/concrete.csv")

try:
    from ucimlrepo import fetch_ucirepo

    concrete = fetch_ucirepo(id=165)          # 165 = this dataset's UCI id
    X = concrete.data.features                # DataFrame, one column per input
    y = concrete.data.targets                 # DataFrame with ONE column

    print(concrete.metadata)                  # source, size, missing values, ...
    print(concrete.variables)                 # name, role, type, units

    # Check the renaming order against the original names before renaming
    print("Original -> new column names:")
    for old, new in zip(X.columns, NAMES):
        print(f"  {old:<40} -> {new}")

    X = X.copy()
    X.columns = NAMES
    y = y.iloc[:, 0].rename("strength")       # one-column DataFrame -> Series
except Exception as err:                      # no connection to archive.ics.uci.edu
    print(f"UCI download failed ({err}); using the GitHub mirror of the same file.")
    raw = pd.read_csv(MIRROR)
    print("Mirror columns:", list(raw.columns))
    X = raw.iloc[:, :8].copy()
    X.columns = NAMES
    y = raw.iloc[:, 8].rename("strength")

os.makedirs("data", exist_ok=True)
X.assign(strength=y).to_csv("data/concrete.csv", index=False)
print(f"Saved data/concrete.csv: {X.shape[0]} rows, {X.shape[1]} inputs + strength")
