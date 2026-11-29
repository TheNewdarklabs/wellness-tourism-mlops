# Step 2 of the pipeline: clean the raw data and create the train/test split.
# Output goes to tourism_project/data/processed/ and is handed to the training
# job as a GitHub Actions artifact (it is not committed to the repo).
import os

import pandas as pd
from sklearn.model_selection import train_test_split

RAW_FILE = os.path.join("tourism_project", "data", "tourism.csv")
OUT_DIR = os.path.join("tourism_project", "data", "processed")
TARGET = "ProdTaken"
TEST_SHARE = 0.25
SEED = 7

# Columns that carry no predictive signal or duplicate another column
#  - "Unnamed: 0" is the old pandas index saved with the file
#  - CustomerID is just a running number
#  - Designation maps one-to-one to ProductPitched (Executive=Basic, Manager=Deluxe, ...)
DROP_COLUMNS = ["Unnamed: 0", "CustomerID", "Designation"]


def clean(df):
    log = []
    start = len(df)

    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    log.append(f"dropped columns {DROP_COLUMNS}")

    # tidy text columns and fix the known typo in Gender
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()
    fixed = int((df["Gender"] == "Fe Male").sum())
    df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
    log.append(f"Gender: relabelled {fixed} 'Fe Male' rows as 'Female'")

    # "Free Lancer" has only a couple of rows, too few to learn anything from
    rare = df["Occupation"].value_counts()
    rare = rare[rare < 10].index.tolist()
    n_rare = int(df["Occupation"].isin(rare).sum())
    df = df[~df["Occupation"].isin(rare)]
    log.append(f"Occupation: removed {n_rare} rows with rare values {rare}")

    # rows without a label cannot be used for training
    df = df.dropna(subset=[TARGET])

    # identical customer records (same answers on every field) would leak
    # between train and test, so keep just one copy
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates()
    log.append(f"removed {n_dup} duplicate rows")

    # one pitch is logged as 127 minutes while the rest are under 40;
    # cap it instead of letting a single typo stretch the scale
    df["DurationOfPitch"] = df["DurationOfPitch"].clip(upper=60)

    df[TARGET] = df[TARGET].astype(int)
    log.append(f"rows: {start} -> {len(df)}")
    return df.reset_index(drop=True), log


def main():
    raw = pd.read_csv(RAW_FILE)
    data, log = clean(raw)
    for line in log:
        print("[prep]", line)

    train, test = train_test_split(
        data, test_size=TEST_SHARE, stratify=data[TARGET], random_state=SEED
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    train.to_csv(os.path.join(OUT_DIR, "train.csv"), index=False)
    test.to_csv(os.path.join(OUT_DIR, "test.csv"), index=False)

    print(f"[prep] train: {train.shape}, buyer rate {train[TARGET].mean():.3f}")
    print(f"[prep] test : {test.shape}, buyer rate {test[TARGET].mean():.3f}")
    print(f"[prep] features kept ({data.shape[1] - 1}): "
          f"{[c for c in data.columns if c != TARGET]}")
    print(f"[prep] files written to {OUT_DIR}/")


if __name__ == "__main__":
    main()
