# Step 1 of the pipeline: register the raw dataset.
# The CSV is versioned inside the repo, so "registering" here means:
#   - confirm the file is where we expect it
#   - confirm the schema (columns + target values) has not changed
#   - print a summary and a fingerprint so each run can be traced to an exact file
import hashlib
import json
import os
import sys

import pandas as pd

DATA_FILE = os.path.join("tourism_project", "data", "tourism.csv")
TARGET = "ProdTaken"

REQUIRED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]


def file_fingerprint(path):
    """Short SHA-256 of the file, used as a simple data version tag."""
    sha = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()[:12]


def main():
    if not os.path.isfile(DATA_FILE):
        sys.exit(f"[register] ERROR: {DATA_FILE} not found")

    df = pd.read_csv(DATA_FILE)

    problems = []
    missing_cols = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing_cols:
        problems.append(f"missing columns: {missing_cols}")
    if TARGET in df.columns and not set(df[TARGET].dropna().unique()) <= {0, 1}:
        problems.append(f"{TARGET} should only contain 0/1")
    if len(df) == 0:
        problems.append("file has no rows")
    if problems:
        sys.exit("[register] ERROR: " + "; ".join(problems))

    extra_cols = [c for c in df.columns if c not in REQUIRED_COLUMNS]
    nulls = df[REQUIRED_COLUMNS].isna().sum()

    summary = {
        "file": DATA_FILE,
        "version": file_fingerprint(DATA_FILE),
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "extra_columns": extra_cols,
        "buyers": int(df[TARGET].sum()),
        "buyer_rate_pct": round(100 * df[TARGET].mean(), 2),
        "cells_missing": int(nulls.sum()),
    }

    print("[register] Dataset passed schema checks")
    print(json.dumps(summary, indent=2))
    if nulls.sum():
        print("[register] Columns with missing values:")
        print(nulls[nulls > 0].to_string())
    print("[register] Distinct values per text column:")
    for col in df.select_dtypes(include=["object", "string"]).columns:
        print(f"  {col:<15} {df[col].nunique():>2} -> {sorted(df[col].dropna().unique())}")


if __name__ == "__main__":
    main()
