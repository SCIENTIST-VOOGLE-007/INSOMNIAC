"""
preprocessing.py
----------------
Central preprocessing module for the Federated Learning Sleep Health project.
All other modules import from here to ensure consistent data handling.
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

# â”€â”€ paths â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
DATASET_PATH = "Sleep_health_and_lifestyle_dataset.csv"
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# â”€â”€ feature lists â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
FEATURE_COLS = [
    "Gender", "Age", "Occupation", "Sleep Duration",
    "Physical Activity Level", "Stress Level",
    "BMI Category", "Heart Rate", "Daily Steps",
    "BP_Systolic", "BP_Diastolic",
]
TARGET_QUALITY = "Sleep Quality"          # binary: 0=poor, 1=good
TARGET_INSOMNIA = "Insomnia Risk Level"   # 0=Low, 1=Medium, 2=High


# â”€â”€ helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def parse_blood_pressure(bp_str: str):
    """Split '120/80' into (120, 80). Returns (NaN, NaN) on failure."""
    try:
        sys, dia = bp_str.strip().split("/")
        return float(sys), float(dia)
    except Exception:
        return np.nan, np.nan


def create_insomnia_risk(row) -> int:
    """
    Rule-based insomnia risk label:
      High   (2) â€“ stress >= 7  OR  sleep < 6 h
      Medium (1) â€“ stress >= 5  OR  sleep < 7 h
      Low    (0) â€“ otherwise
    """
    stress = row["Stress Level"]
    sleep = row["Sleep Duration"]
    disorder = str(row.get("Sleep Disorder", "None"))

    if stress >= 7 or sleep < 6 or disorder == "Insomnia":
        return 2   # High
    elif stress >= 5 or sleep < 7:
        return 1   # Medium
    else:
        return 0   # Low


def create_sleep_quality_label(quality_score: float) -> int:
    """Binary label: 1 = good sleep (score >= 7), 0 = poor sleep."""
    return 1 if quality_score >= 7 else 0


# â”€â”€ main preprocessing pipeline â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def load_and_preprocess(dataset_path: str = DATASET_PATH):
    """
    Full preprocessing pipeline.

    Returns
    -------
    X_scaled : np.ndarray  â€“ scaled feature matrix
    y_quality : np.ndarray â€“ binary sleep-quality labels
    y_insomnia : np.ndarray â€“ 3-class insomnia-risk labels
    feature_names : list[str]
    scaler : StandardScaler (fitted)
    label_encoders : dict   â€“ fitted LabelEncoders keyed by column name
    df_processed : pd.DataFrame â€“ full processed frame (for analysis)
    """
    df = pd.read_csv(dataset_path)

    # â”€â”€ 1. drop unused columns â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    df.drop(columns=["Person ID"], errors="ignore", inplace=True)

    # â”€â”€ 2. handle missing values â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    df["Sleep Disorder"].fillna("None", inplace=True)
    df.dropna(inplace=True)

    # â”€â”€ 3. parse blood pressure â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    bp_parsed = df["Blood Pressure"].apply(parse_blood_pressure)
    df["BP_Systolic"] = bp_parsed.apply(lambda x: x[0])
    df["BP_Diastolic"] = bp_parsed.apply(lambda x: x[1])
    df.drop(columns=["Blood Pressure"], inplace=True)

    # â”€â”€ 4. create target variables â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    df[TARGET_QUALITY] = df["Quality of Sleep"].apply(create_sleep_quality_label)
    df[TARGET_INSOMNIA] = df.apply(create_insomnia_risk, axis=1)

    # â”€â”€ 5. encode categorical features â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    label_encoders = {}
    for col in ["Gender", "Occupation", "BMI Category"]:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    # â”€â”€ 6. build feature matrix â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    X = df[FEATURE_COLS].copy()
    y_quality = df[TARGET_QUALITY].values
    y_insomnia = df[TARGET_INSOMNIA].values

    # â”€â”€ 7. scale numerical features â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    df_processed = df.copy()
    df_processed[FEATURE_COLS] = X_scaled   # store scaled values for analysis

    return X_scaled, y_quality, y_insomnia, FEATURE_COLS, scaler, label_encoders, df_processed


def split_for_centralized(X, y_quality, y_insomnia, test_size=0.2, random_state=42):
    """Standard train/test split for the centralized baseline model."""
    X_tr, X_te, yq_tr, yq_te, yi_tr, yi_te = train_test_split(
        X, y_quality, y_insomnia,
        test_size=test_size, random_state=random_state, stratify=y_quality
    )
    return X_tr, X_te, yq_tr, yq_te, yi_tr, yi_te


def partition_for_clients(X, y_quality, y_insomnia, num_clients: int = 3, random_state: int = 42):
    """
    Split dataset into `num_clients` non-overlapping partitions.
    Each partition is saved as a CSV in the data/ directory.

    Returns list of (X_i, yq_i, yi_i) tuples.
    """
    np.random.seed(random_state)
    n = len(X)
    indices = np.random.permutation(n)
    splits = np.array_split(indices, num_clients)

    partitions = []
    for i, idx in enumerate(splits):
        Xi = X[idx]
        yqi = y_quality[idx]
        yii = y_insomnia[idx]

        # save to CSV for reuse
        df_part = pd.DataFrame(Xi, columns=FEATURE_COLS)
        df_part[TARGET_QUALITY] = yqi
        df_part[TARGET_INSOMNIA] = yii
        path = os.path.join(DATA_DIR, f"client_{i+1}_data.csv")
        df_part.to_csv(path, index=False)

        partitions.append((Xi, yqi, yii))
        print(f"[Preprocessing] Client {i+1}: {len(idx)} samples â†’ {path}")

    return partitions


def load_client_data(client_id: int):
    """Load a previously saved client partition from CSV."""
    path = os.path.join(DATA_DIR, f"client_{client_id}_data.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Client data not found at {path}. "
            "Run preprocessing.py directly first to generate partitions."
        )
    df = pd.read_csv(path)
    X = df[FEATURE_COLS].values
    y_quality = df[TARGET_QUALITY].values
    y_insomnia = df[TARGET_INSOMNIA].values
    return X, y_quality, y_insomnia


def save_full_preprocessed(X, y_quality, y_insomnia):
    """Persist the full preprocessed dataset for the centralized model."""
    df = pd.DataFrame(X, columns=FEATURE_COLS)
    df[TARGET_QUALITY] = y_quality
    df[TARGET_INSOMNIA] = y_insomnia
    path = os.path.join(DATA_DIR, "full_preprocessed.csv")
    df.to_csv(path, index=False)
    print(f"[Preprocessing] Full dataset saved â†’ {path}")


# â”€â”€ run standalone to generate all partitions â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
if __name__ == "__main__":
    print("=" * 60)
    print("  Sleep Health Dataset â€“ Preprocessing Pipeline")
    print("=" * 60)

    X, y_quality, y_insomnia, feat_names, scaler, les, df_proc = load_and_preprocess()

    print(f"\nDataset shape : {X.shape}")
    print(f"Features      : {feat_names}")
    print(f"Sleep Quality distribution  : {dict(zip(*np.unique(y_quality, return_counts=True)))}")
    print(f"Insomnia Risk distribution  : {dict(zip(*np.unique(y_insomnia, return_counts=True)))}")

    save_full_preprocessed(X, y_quality, y_insomnia)

    print("\nGenerating client partitions (3 clients) â€¦")
    partition_for_clients(X, y_quality, y_insomnia, num_clients=3)

    print("\n[Preprocessing] Done. All files saved in ./data/")

