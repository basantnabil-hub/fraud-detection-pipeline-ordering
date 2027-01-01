"""
cluster_ops.py

Clustering utilities used by the cluster-based pipelines.

Public API:
- kmeans_cluster
- smote_per_cluster
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Any, Union
import inspect
import numpy as np

from config import CFG
from data_prep import deficit_to_target_percent
from imblearn.over_sampling import SMOTE


# -----------------------------
# Small compatibility helpers
# -----------------------------
def _supports_param(callable_obj, param_name: str) -> bool:
    try:
        sig = inspect.signature(callable_obj)
        return param_name in sig.parameters
    except Exception:
        return False


def _make_kmeans(n_clusters: int, random_state: int):
    from sklearn.cluster import KMeans

    # sklearn compatibility: n_init="auto" may not exist on older versions
    try:
        return KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
    except TypeError:
        return KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)


def _make_smote(sampling_strategy: dict, k_neighbors: int, random_state: int):
    # imblearn compatibility: n_jobs may or may not exist depending on version
    kwargs = dict(
        sampling_strategy=sampling_strategy,
        k_neighbors=int(k_neighbors),
        random_state=int(random_state),
    )
    if _supports_param(SMOTE.__init__, "n_jobs"):
        kwargs["n_jobs"] = -1

    try:
        return SMOTE(**kwargs)
    except TypeError:
        # safety fallback if signature detection lied (rare)
        kwargs.pop("n_jobs", None)
        return SMOTE(**kwargs)


# -----------------------------
# Clustering: KMeans
# -----------------------------
def kmeans_cluster(
    X: np.ndarray,
    n_clusters: Optional[int] = None,
    random_state: Optional[int] = None,
    max_fit_samples: Optional[int] = None,
    # Backward-compat aliases (some versions of pipelines.py used these)
    k: Optional[int] = None,
    return_model: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Any]]:
    """
    Assign a KMeans cluster label for every row in X.

    Supports:
    - n_clusters (preferred)
    - k (alias, for backward compatibility)
    - optional subsample fit for speed
    - return_model=True if some older code expects (labels, model)
    """
    rs = CFG.random_state if random_state is None else int(random_state)

    if n_clusters is None:
        n_clusters = k
    if n_clusters is None:
        n_clusters = getattr(CFG, "kmeans_k", 8)
    n_clusters = int(n_clusters)

    n = len(X)
    max_n = int(max_fit_samples if max_fit_samples is not None else getattr(CFG, "kmeans_max_fit_samples", 100_000))

    km = _make_kmeans(n_clusters=n_clusters, random_state=rs)

    if n > max_n:
        rng = np.random.RandomState(rs)
        idx = rng.choice(n, size=max_n, replace=False)
        km.fit(X[idx])
        labels = km.predict(X)
    else:
        labels = km.fit_predict(X)

    labels = labels.astype(int)
    if return_model:
        return labels, km
    return labels


# -----------------------------
# Cluster-aware SMOTE
# -----------------------------


def _smote_to_minority_count(
    Xc: np.ndarray,
    yc: np.ndarray,
    target_minority_count: int,
    random_state: int,
    minority_label: int,
    max_k: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Oversample minority in this cluster up to target_minority_count.

    - If n_minority < 2: fallback to duplication (NO crash).
    - Else: SMOTE with adaptive k_neighbors.
    """
    Xc = np.asarray(Xc)
    yc = np.asarray(yc)

    idx_min = np.where(yc == minority_label)[0]
    n_min = int(len(idx_min))

    if target_minority_count <= n_min:
        return Xc, yc

    needed = int(target_minority_count - n_min)
    rng = np.random.RandomState(int(random_state))

    # Single-class cluster guard: after GAN+ENN a cluster can become ALL minority
    # (all fraud, no legit). SMOTE.fit_resample requires BOTH classes and would
    # raise "The target 'y' needs to have more than 1 class". Duplicate minority
    # up to the target instead of crashing. (No-op on datasets/seeds where every
    # cluster keeps both classes, e.g. the ULB runs — so locked results are safe.)
    # n_min > 0 here: the all-majority case (n_min == 0) is handled just below.
    if n_min > 0 and len(np.unique(yc)) < 2:
        dup_idx = rng.choice(idx_min, size=needed, replace=True)
        X_new = np.vstack([Xc, Xc[dup_idx]])
        y_new = np.concatenate([yc, np.full(needed, minority_label, dtype=yc.dtype)])
        return X_new, y_new

    # Too few minority samples -> duplication fallback
    if n_min < 2:
        if n_min == 0:
            # cannot generate minority from nothing
            return Xc, yc
        dup_idx = rng.choice(idx_min, size=needed, replace=True)
        X_new = np.vstack([Xc, Xc[dup_idx]])
        y_new = np.concatenate([yc, np.full(needed, minority_label, dtype=yc.dtype)])
        return X_new, y_new

    k_neighbors = min(int(max_k), n_min - 1)
    if k_neighbors < 1:
        # extra safety
        dup_idx = rng.choice(idx_min, size=needed, replace=True)
        X_new = np.vstack([Xc, Xc[dup_idx]])
        y_new = np.concatenate([yc, np.full(needed, minority_label, dtype=yc.dtype)])
        return X_new, y_new

    sm = _make_smote(
        sampling_strategy={minority_label: int(target_minority_count)},
        k_neighbors=int(k_neighbors),
        random_state=int(random_state),
    )
    X_res, y_res = sm.fit_resample(Xc, yc)
    return X_res, y_res


def smote_per_cluster(
    X: np.ndarray,
    y: np.ndarray,
    labels: np.ndarray,
    target_fraud_percentage: Optional[float] = None,
    target_percentage: Optional[float] = None,  # backward-compat alias
    fraud_label: Optional[int] = None,
    random_state: Optional[int] = None,
    n_total_to_add: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Run SMOTE inside each cluster and return ONLY the synthetic rows to append.

    Two modes:
    A) n_total_to_add is None (default, backward-compatible):
       Each cluster independently targets target_fraud_percentage locally.
       Works correctly when the dataset starts near 0% fraud (e.g. real data).
       Can overshoot globally if clusters are highly uneven (e.g. after GAN).

    B) n_total_to_add is set (recommended when calling after GAN):
       The global number of synthetics to add is fixed up-front.
       It is distributed across clusters proportionally by each cluster's
       fraud count. This guarantees the global fraud% hits the target exactly,
       regardless of how unevenly fraud is distributed across clusters.

    Returns:
      xs_all (n_added, d), ys_all (n_added,), info dict
    """
    fraud_label = CFG.fraud_label if fraud_label is None else int(fraud_label)
    rs = CFG.random_state if random_state is None else int(random_state)

    if target_fraud_percentage is None and target_percentage is None:
        raise ValueError("smote_per_cluster requires target_fraud_percentage (or target_percentage alias).")
    tgt = float(target_fraud_percentage if target_fraud_percentage is not None else target_percentage)

    xs_list = []
    ys_list = []
    per_cluster: Dict[int, Dict[str, Any]] = {}

    uniq = [c for c in np.unique(labels) if True]  # keep all clusters

    # ── MODE B: Global budget distributed proportionally ─────────────────
    if n_total_to_add is not None and int(n_total_to_add) > 0:
        n_budget = int(n_total_to_add)

        # Count fraud per cluster to compute proportional allocation
        cluster_fraud_counts = {}
        for c in uniq:
            mask = labels == c
            yc = y[mask]
            cluster_fraud_counts[int(c)] = int((yc == fraud_label).sum())

        total_fraud = sum(cluster_fraud_counts.values())

        # Allocate budget proportionally; clusters with 0 fraud get 0
        allocations: Dict[int, int] = {}
        if total_fraud == 0:
            # Fallback: distribute equally
            base = n_budget // len(uniq)
            remainder = n_budget - base * len(uniq)
            for i, c in enumerate(uniq):
                allocations[int(c)] = base + (1 if i < remainder else 0)
        else:
            # Proportional allocation by fraud count
            raw = {int(c): (cluster_fraud_counts[c] / total_fraud) * n_budget
                   for c in uniq}
            # Floor allocations
            floors = {c: int(v) for c, v in raw.items()}
            assigned = sum(floors.values())
            remainder = n_budget - assigned
            # Distribute remainder to clusters with largest fractional parts
            fracs = sorted(
                [(c, raw[c] - floors[c]) for c in raw],
                key=lambda x: -x[1]
            )
            for i in range(remainder):
                floors[fracs[i][0]] += 1
            allocations = floors

        # Generate synthetics per cluster using allocated budget
        for c in uniq:
            alloc = allocations.get(int(c), 0)
            if alloc <= 0:
                per_cluster[int(c)] = {"added": 0, "note": "Zero allocation"}
                continue

            mask = labels == c
            Xc = X[mask]
            yc = y[mask]
            n_c = int(len(yc))
            fraud_c = int((yc == fraud_label).sum())
            legit_c = n_c - fraud_c

            target_minority_count = fraud_c + alloc

            X_res, y_res = _smote_to_minority_count(
                Xc, yc,
                target_minority_count=target_minority_count,
                random_state=rs,
                minority_label=fraud_label,
                max_k=CFG.smote_k,
            )

            added = int(len(y_res) - len(yc))
            if added <= 0:
                per_cluster[int(c)] = {
                    "n": n_c, "fraud": fraud_c, "legit": legit_c,
                    "added": 0, "note": "SKIPPED (no synthetic generated)",
                }
                continue

            X_syn = X_res[len(Xc):]
            y_syn = y_res[len(yc):]

            # Hard cap to allocation
            if len(y_syn) > alloc:
                X_syn = X_syn[:alloc]
                y_syn = y_syn[:alloc]
                added = alloc

            xs_list.append(X_syn)
            ys_list.append(y_syn)

            per_cluster[int(c)] = {
                "n": n_c, "fraud": fraud_c, "legit": legit_c,
                "added": int(added), "note": "Mode B — proportional budget",
            }

    # ── MODE A: Local deficit per cluster (original behavior) ─────────────
    else:
        for c in uniq:
            mask = labels == c
            Xc = X[mask]
            yc = y[mask]
            n_c = int(len(yc))
            if n_c == 0:
                continue

            fraud_c = int((yc == fraud_label).sum())
            legit_c = n_c - fraud_c

            n_need = int(deficit_to_target_percent(yc, tgt))
            if n_need <= 0:
                per_cluster[int(c)] = {
                    "n": n_c, "fraud": fraud_c, "legit": legit_c,
                    "added": 0, "note": "Already at/above target in this cluster",
                }
                continue

            target_minority_count = fraud_c + n_need

            X_res, y_res = _smote_to_minority_count(
                Xc, yc,
                target_minority_count=target_minority_count,
                random_state=rs,
                minority_label=fraud_label,
                max_k=CFG.smote_k,
            )

            added = int(len(y_res) - len(yc))
            if added <= 0:
                per_cluster[int(c)] = {
                    "n": n_c, "fraud": fraud_c, "legit": legit_c,
                    "added": 0, "note": "SKIPPED (no synthetic generated)",
                }
                continue

            X_syn = X_res[len(Xc):]
            y_syn = y_res[len(yc):]

            if len(y_syn) > n_need:
                X_syn = X_syn[:n_need]
                y_syn = y_syn[:n_need]
                added = n_need

            xs_list.append(X_syn)
            ys_list.append(y_syn)

            per_cluster[int(c)] = {
                "n": n_c, "fraud": fraud_c, "legit": legit_c,
                "added": int(added), "note": "Mode A — local deficit",
            }

    # ── Assemble output ───────────────────────────────────────────────────
    if len(xs_list) == 0:
        xs_all = np.empty((0, X.shape[1]), dtype=float)
        ys_all = np.empty((0,), dtype=int)
    else:
        xs_all = np.vstack(xs_list).astype(float)
        ys_all = np.concatenate(ys_list).astype(int)

    info = {
        "n_clusters": int(len(np.unique(labels))),
        "total_smote_added": int(len(ys_all)),
        "per_cluster": per_cluster,
    }
    return xs_all, ys_all, info
