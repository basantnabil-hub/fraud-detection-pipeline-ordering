"""Load ULB or BAF data, create stratified splits, and scale features.
Also provides random seeding and target-fraud sample-count calculations."""

import os, random
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from dataclasses import dataclass
from config import CFG

# optional torch seeding if available
try:
    import torch
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False

@dataclass
class Splits:
    x_train: np.ndarray
    x_val: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler | None
    
    # Indices for tracking rows across splits.
    idx_train: np.ndarray | None = None
    idx_val: np.ndarray | None = None
    idx_test: np.ndarray | None = None
    
    
def set_seed(seed=None):
    """Seed Python, NumPy, and available PyTorch generators.
    Use the current CFG.random_state when seed is omitted."""
    if seed is None:
        seed = CFG.random_state

    random.seed(seed)
    np.random.seed(seed)

    if _HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            
def load_data(path=None):
    """Load and preprocess the selected dataset.
    Use CFG.baf_data_path for BAF; otherwise use path or CFG.data_path."""
    import numpy as np

    if str(getattr(CFG, "dataset", "ulb")).lower() == "baf":
        return _load_baf()

    if path is None:
        path = CFG.data_path

    print(f"📥 Loading data from: {path}")
    
    # 1. Check if file exists
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")
    
    # 2. Load with error handling
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise IOError(f"Failed to read CSV {path}: {e}")
    
    print(f"   📊 Raw data shape: {df.shape}")
    
    # 3. Validate required column
    if "Class" not in df.columns:
        # Fallback for datasets like Spambase / KEEL .dat/.data without headers
        try:
            df = pd.read_csv(CFG.data_path, header=None)
            df.columns = [f"f{i}" for i in range(df.shape[1] - 1)] + ["Class"]
            print("ℹ  No 'Class' column found. Re-read with header=None and assumed last column is label.")
        except Exception as e:
            raise KeyError(f"Expected 'Class' label column not found and fallback failed: {e}")
        #if "Class" not in df.columns:
        #    raise KeyError("CSV must contain 'Class' column for labels")

    
    # 4. Clean the class column.
    
    # Remove NaN from Class
    nan_mask = df["Class"].isna()
    if nan_mask.any():
        nan_count = nan_mask.sum()
        print(f"   ⚠  Removing {nan_count} rows with NaN in 'Class' column")
        df = df[~nan_mask]
    
    # Convert Class to numeric safely
    try:
        # Try direct conversion
        y = df["Class"].astype(int).values
    except (ValueError, TypeError):
        print(f"   ⚠  'Class' contains non-numeric values, attempting conversion...")
        # Try to convert strings like "0", "1", "1.0" to int
        df["Class"] = pd.to_numeric(df["Class"], errors='coerce')
        nan_mask = df["Class"].isna()
        if nan_mask.any():
            nan_count = nan_mask.sum()
            print(f"   ⚠  Removing {nan_count} rows with non-convertible 'Class' values")
            df = df[~nan_mask]
        y = df["Class"].astype(int).values
    
    # 5. Validate binary labels
    unique_labels = np.unique(y)
    if len(unique_labels) != 2:
        print(f"   ⚠  Warning: Expected binary labels, found {len(unique_labels)} unique values: {unique_labels}")
        # For fraud detection, ensure we have at least fraud (1) and legit (0)
        if 0 not in unique_labels or 1 not in unique_labels:
            print(f"   🔧 Mapping: min={unique_labels.min()} -> 0, max={unique_labels.max()} -> 1")
            y = np.where(y == unique_labels.min(), 0, 1)
    
    # 6. Clean feature columns
    X_df = df.drop(columns=["Class"])
    
    # Check for infinite values
    inf_mask = np.isinf(X_df.select_dtypes(include=[np.number])).any()
    if inf_mask.any():
        inf_cols = inf_mask[inf_mask].index.tolist()
        print(f"   ⚠  Found infinite values in columns: {inf_cols}")
        for col in inf_cols:
            # Replace inf with max finite value
            col_max = X_df[col][np.isfinite(X_df[col])].max()
            col_min = X_df[col][np.isfinite(X_df[col])].min()
            X_df[col] = X_df[col].replace([np.inf], col_max)
            X_df[col] = X_df[col].replace([-np.inf], col_min)
    
    # Check for NaN in features
    nan_counts = X_df.isna().sum()
    if nan_counts.any():
        nan_cols = nan_counts[nan_counts > 0].index.tolist()
        print(f"   ⚠  Filling NaN in {len(nan_cols)} columns with median values")
        for col in nan_cols:
            median_val = X_df[col].median()
            X_df[col].fillna(median_val, inplace=True)
    
    # 7. Convert to numpy arrays
    X = X_df.astype(float).values
    
    # 8. Final validation
    print(f"   ✅ Clean data shape: X={X.shape}, y={y.shape}")
    print(f"   ✅ Fraud ratio: {y.mean():.4%} ({y.sum()} frauds, {len(y)-y.sum()} legit)")
    print(f"   ✅ Data types: X={X.dtype}, y={y.dtype}")
    
    if len(y) == 0:
        raise ValueError("No valid data after cleaning! Check your input file.")
    
    return X, y

def _load_baf():
    """
    BAF Base loader. Output is an all-numeric (X, y) ready for split_and_scale(),
    so the rest of the pipeline (SMOTE / GAN / classifiers) needs no changes.

    Steps: target out -> pin category sets from FULL file -> early stratified
    subsample (native ~1.1% prevalence preserved) -> drop dead cols -> -1
    sentinels to NaN on COUNT cols only -> missing-indicator -> median impute ->
    fixed-width one-hot -> numeric matrix.
    """
    import numpy as np, pandas as pd
    from sklearn.model_selection import train_test_split

    path  = CFG.baf_data_path
    seed  = int(getattr(CFG, "random_state", 42))
    sub_n = getattr(CFG, "baf_subsample_n", 250_000)

    print(f"📥 Loading BAF from: {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"BAF data file not found: {path}")
    df_full = pd.read_csv(path)
    print(f"   📊 Raw BAF shape: {df_full.shape}")

    # target out first
    y_full  = df_full[CFG.baf_target].astype(int).values
    df_full = df_full.drop(columns=[CFG.baf_target])

    # pin one-hot categories from the FULL file so width is identical across seeds
    # (a rare category like employment_status_CG missed by one subsample would
    #  otherwise shift the feature count and misalign seeds)
    cat_categories = {c: sorted(df_full[c].dropna().unique().tolist())
                      for c in CFG.baf_nominal_cols if c in df_full.columns}

    # early stratified subsample — keeps native prevalence, fits a T4
    if sub_n is not None and sub_n < len(df_full):
        df, _, y, _ = train_test_split(
            df_full, y_full, train_size=int(sub_n), stratify=y_full, random_state=seed)
        df = df.reset_index(drop=True)
    else:
        df, y = df_full, y_full

    # drop constant / temporal columns
    df = df.drop(columns=[c for c in CFG.baf_drop_cols if c in df.columns])

    # -1 sentinel -> NaN on COUNT columns ONLY (credit_risk_score / intended_balcon
    # negatives are genuine values, NOT missing)
    for c in CFG.baf_sentinel_count_cols:
        if c in df.columns:
            df[c] = df[c].where(df[c] != -1, np.nan)

    # explicit missing-indicator BEFORE imputing
    for c in CFG.baf_missing_indicator_cols:
        if c in df.columns:
            df[c + "_is_missing"] = df[c].isna().astype(int)

    # median impute remaining NaNs
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Encode using the category vocabulary collected from the full source file.
    for c, cats in cat_categories.items():
        df[c] = pd.Categorical(df[c], categories=cats)
    df = pd.get_dummies(df, columns=list(cat_categories.keys()), dtype=float)

    X = df.astype(float).values
    y = np.asarray(y, dtype=int)
    print(f"   ✅ BAF ready: X={X.shape}, fraud={y.mean():.4%} ({y.sum()} frauds), n_features={X.shape[1]}")
    if len(y) == 0:
        raise ValueError("No valid BAF data after loading! Check CFG.baf_data_path.")
    return X, y


def split_and_scale(X, y, seed=None) -> Splits:
    """Create stratified training, validation, and test splits.
    Remove constant training features and fit the scaler on training data only."""
    if seed is None:
        seed = CFG.random_state

    # 1. Validate input
    if len(X) != len(y):
        raise ValueError(f"X and y length mismatch: X={len(X)}, y={len(y)}")

    if len(np.unique(y)) < 2:
        raise ValueError(f"Need at least 2 classes, found: {np.unique(y)}")

    print(f"   📊 Splitting {len(X)} samples... (seed={seed})")

    # 2. Create indices array for tracking
    idx = np.arange(len(y))
    
    # 3. Stratified split (train/test) WITH INDICES
    Xtr, Xte, ytr, yte, idx_tr, idx_te = train_test_split(
        X, y, idx,
        test_size=CFG.test_size,
        stratify=y,
        random_state=seed
    )

    # 4. Stratified split (train/val) WITH INDICES
    Xtr, Xval, ytr, yval, idx_tr, idx_val = train_test_split(
        Xtr, ytr, idx_tr,
        test_size=CFG.val_size,
        stratify=ytr,
        random_state=seed
    )

    print(f"   ✅ Split sizes: Train={len(Xtr)}, Val={len(Xval)}, Test={len(Xte)}")
    print(f"   ✅ Fraud ratios: Train={ytr.mean():.4%}, Val={yval.mean():.4%}, Test={yte.mean():.4%}")

    # 5. Scaling (optional)
    scaler = None
    if CFG.scale_features:
        # Check for constant features before scaling
        constant_features = np.where(np.std(Xtr, axis=0) == 0)[0]
        if len(constant_features) > 0:
            print(f"   ⚠  Found {len(constant_features)} constant features, removing before scaling")
            Xtr = np.delete(Xtr, constant_features, axis=1)
            Xval = np.delete(Xval, constant_features, axis=1)
            Xte = np.delete(Xte, constant_features, axis=1)

        scaler = StandardScaler().fit(Xtr)
        Xtr = scaler.transform(Xtr)
        Xval = scaler.transform(Xval)
        Xte = scaler.transform(Xte)

        print(f"   ✅ Features scaled (mean=0, std=1)")

    # 6. Return the splits and row indices.
    return Splits(
        x_train=Xtr, x_val=Xval, x_test=Xte,
        y_train=ytr, y_val=yval, y_test=yte,
        scaler=scaler,
        # Return the split indices.
        idx_train=idx_tr, idx_val=idx_val, idx_test=idx_te
        )

    
    
    
def deficit_to_target_percent(y_train: np.ndarray, target_percentage: float, fraud_label: int = None) -> int:
    """
    How many MINORITY rows to ADD to reach target fraud percentage.
    """
    from config import CFG
    
    if fraud_label is None:
        fraud_label = CFG.fraud_label
    
    current_fraud = np.sum(y_train == fraud_label)
    current_total = len(y_train)
    
    if current_fraud == 0:
        return 0
    
    target_fraction = target_percentage / 100.0
    
    if current_fraud / current_total >= target_fraction:
        return 0
    
    # Round up to the required whole number of rows.
    n_samples = (target_fraction * current_total - current_fraud) / (1 - target_fraction)
    
    return max(0, int(np.ceil(n_samples)))


def ensure_outdir(path: str):
    os.makedirs(path, exist_ok=True)

