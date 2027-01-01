"""SMOTE generation and majority-class cleaning with ENN and Tomek Links.
Cleaning functions can return retained-row indices for origin tracking."""

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import TomekLinks, EditedNearestNeighbours
from config import CFG


# ============================
# SMOTE GENERATION
# ============================

def smote_new(
    X,
    y,
    minority_label=1,
    target_percentage=None,
    target_fraud_percentage=None,   # <-- alias supported
    k=None,
    k_neighbors=None,
    random_state=None
):
    """
    SMOTE oversampling to reach a target fraud percentage (in percent, e.g., 10.0).

    Supports BOTH:
      - target_percentage
      - target_fraud_percentage (alias used by pipelines.py)
    """
    import numpy as np
    from imblearn.over_sampling import SMOTE
    from data_prep import deficit_to_target_percent
    from config import CFG

    # Resolve the target-percentage aliases.
    if target_percentage is None and target_fraud_percentage is not None:
        target_percentage = target_fraud_percentage

    if target_percentage is None:
        target_percentage = CFG.target_fraud_percentage

    X = np.asarray(X)
    y = np.asarray(y)

    # Decide k
    if k_neighbors is None and k is not None:
        k_neighbors = k
    if k_neighbors is None:
        k_neighbors = CFG.smote_k

    n_needed = deficit_to_target_percent(y, target_percentage)
    if n_needed <= 0:
        return np.empty((0, X.shape[1])), np.empty((0,), dtype=int)

    sm = SMOTE(
        sampling_strategy={minority_label: int(np.sum(y == minority_label) + n_needed)},
        k_neighbors=int(k_neighbors),
        random_state=(CFG.random_state if random_state is None else int(random_state))
    )

    X_res, y_res = sm.fit_resample(X, y)

    # Return only the newly generated minority rows.
    new_count = len(y_res) - len(y)
    X_syn = X_res[-new_count:]
    y_syn = y_res[-new_count:]

    return X_syn, y_syn


def apply_tomek(x, y, return_indices: bool = False):
    """
    Apply Tomek Links cleaning.
    If return_indices=True, also return keep_idx (indices into the ORIGINAL input x/y).

    Robust:
    - Uses tl.sample_indices_ if available (best).
    - Otherwise reconstructs keep_idx by linear subsequence matching (low-memory, safe).
    """
    import numpy as np
    from imblearn.under_sampling import TomekLinks

    x = np.asarray(x)
    y = np.asarray(y)

    print(f"🔧 apply_tomek() called:")
    print(f"   Input shape: X={x.shape}, y={y.shape}")
    print(f"   Class distribution: {np.unique(y, return_counts=True)}")

    tl = TomekLinks(n_jobs=-1, sampling_strategy="majority")
    x_res, y_res = tl.fit_resample(x, y)

    removed_count = len(x) - len(x_res)
    print(f"   Output shape: X={x_res.shape}, y={y_res.shape}")
    print(f"   Samples removed: {removed_count}")

    if not return_indices:
        return x_res, y_res

    # ---------- 1) Preferred: imblearn exposes sample_indices_ ----------
    if hasattr(tl, "sample_indices_"):
        keep_idx = np.asarray(tl.sample_indices_, dtype=int)
        if len(keep_idx) != len(x_res):
            raise RuntimeError(
                f"Tomek keep_idx length mismatch: {len(keep_idx)} != {len(x_res)}"
            )
        return x_res, y_res, keep_idx

    # ---------- 2) Fallback: LOW-MEMORY subsequence matching ----------
    # Assumption (true for imblearn under-samplers): x_res/y_res is x/y with some rows removed, order preserved.
    keep_idx_list = []
    i, j = 0, 0
    n, m = len(y), len(y_res)

    # Fast path if nothing removed
    if n == m:
        keep_idx = np.arange(n, dtype=int)
        return x_res, y_res, keep_idx

    while i < n and j < m:
        # Match both label + row exactly (Tomek doesn't modify values)
        if y[i] == y_res[j] and np.array_equal(x[i], x_res[j]):
            keep_idx_list.append(i)
            j += 1
        i += 1

    if j != m:
        raise RuntimeError(
            "Failed to reconstruct Tomek keep indices (fallback). "
            "This indicates unexpected reordering or data modification."
        )

    keep_idx = np.asarray(keep_idx_list, dtype=int)

    if len(keep_idx) != len(x_res):
        raise RuntimeError(
            f"Reconstructed keep_idx length mismatch: {len(keep_idx)} != {len(x_res)}"
        )
        
    return x_res, y_res, keep_idx
    
def apply_enn(x, y, n_neighbors: int = 3, return_indices: bool = False):
    """Apply ENN to majority-class samples and optionally return retained indices.
    With n_neighbors=3 and the default kind_sel="all", a majority sample
    is removed if any of its three neighbours belongs to the other class.
    Minority-class samples are retained."""
    import numpy as np
    from imblearn.under_sampling import EditedNearestNeighbours

    x = np.asarray(x)
    y = np.asarray(y)

    enn = EditedNearestNeighbours(
        n_neighbors=int(n_neighbors),
        sampling_strategy="majority",
        n_jobs=-1
    )

    x_res, y_res = enn.fit_resample(x, y)

    if not return_indices:
        return x_res, y_res

    # Preferred: imblearn exposes sample_indices_
    if hasattr(enn, "sample_indices_"):
        keep_idx = np.asarray(enn.sample_indices_, dtype=int)
        return x_res, y_res, keep_idx

    # Fallback: match rows and labels, allowing class-wise output ordering.
    # Keep a queue for each key so duplicate input rows retain distinct indices.
    from collections import defaultdict, deque

    indices = defaultdict(deque)
    for i, (row, label) in enumerate(zip(x, y)):
        indices[(label, row.tobytes())].append(i)

    keep_idx = []
    for row, label in zip(x_res, y_res):
        key = (label, row.tobytes())
        if not indices[key]:
            raise RuntimeError("apply_enn(): could not reconstruct keep_idx reliably.")
        keep_idx.append(indices[key].popleft())

    keep_idx = np.asarray(keep_idx, dtype=int)
    return x_res, y_res, keep_idx


