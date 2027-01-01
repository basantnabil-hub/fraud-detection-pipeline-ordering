"""Resampling pipelines with row-origin flags and cached GAN models.
The guided GAN trains its discriminator on real fraud and uses fraud rows
in the current dataset as the generator guidance pool."""

import numpy as np
import hashlib
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Dict, Optional, Any, Tuple
from config import CFG
from data_prep import deficit_to_target_percent
from sampling_ops import smote_new, apply_tomek, apply_enn
from cluster_ops import kmeans_cluster, smote_per_cluster
from gan_wrappers import CTGANMinority, SMOTifiedGANMinority

# Flags for each row (for analysis / tracking)
REAL = 0
SMOTE_SYN = 1
GAN_SYN = 2


# Cleaning records belong to one pipeline run, including nested pipeline calls.
_CLEANING_STEPS = ContextVar("cleaning_steps", default=None)


@contextmanager
def collect_cleaning_stats():
    """Collect per-step removal counts without changing pipeline return values."""
    steps = []
    token = _CLEANING_STEPS.set(steps)
    try:
        yield steps
    finally:
        _CLEANING_STEPS.reset(token)


def _record_cleaning(stage, y_before, flags_before, y_after, flags_after):
    steps = _CLEANING_STEPS.get()
    if steps is None:
        return

    record = {
        "stage": stage,
        "samples_before": len(y_before),
        "samples_after": len(y_after),
        "removed_total": len(y_before) - len(y_after),
    }
    for name, origin in (("real", REAL), ("smote", SMOTE_SYN), ("gan", GAN_SYN)):
        record[f"removed_{name}"] = int(
            np.count_nonzero(flags_before == origin)
            - np.count_nonzero(flags_after == origin)
        )

    fraud_before = y_before == CFG.fraud_label
    fraud_after = y_after == CFG.fraud_label
    record["removed_fraud"] = int(
        np.count_nonzero(fraud_before) - np.count_nonzero(fraud_after)
    )
    record["removed_legit"] = record["removed_total"] - record["removed_fraud"]
    record["removed_real_fraud"] = int(
        np.count_nonzero(fraud_before & (flags_before == REAL))
        - np.count_nonzero(fraud_after & (flags_after == REAL))
    )
    record["removed_real_legit"] = record["removed_real"] - record["removed_real_fraud"]
    steps.append(record)


# Cache for trained GAN models (fit once, generate many times)
_GAN_CACHE: Dict[str, Any] = {}


# -----------------------------
# Small helpers
# -----------------------------
def _hash_array(a: np.ndarray) -> str:
    return hashlib.md5(a.tobytes()).hexdigest()[:16]


def _ensure_flags(y: np.ndarray, flags: Optional[np.ndarray]) -> np.ndarray:
    if flags is None:
        return np.full(len(y), REAL, dtype=int)
    return flags.astype(int)


def _append(x, y, flags, x_new, y_new, flag_value: int):
    if x_new is None or len(x_new) == 0:
        return x, y, flags
    x_out = np.vstack([x, x_new])
    y_out = np.concatenate([y, y_new])
    flags_out = np.concatenate([flags, np.full(len(y_new), flag_value, dtype=int)])
    return x_out, y_out, flags_out


def _split_real_and_guidance_fraud(
    x: np.ndarray,
    y: np.ndarray,
    flags: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Option B rule:
    - real_fraud_for_discriminator = fraud rows where flags == REAL
    - guidance_pool_for_generator  = ALL fraud rows (REAL + SMOTE_SYN + GAN_SYN if present)
      (but usually we only want REAL + SMOTE_SYN before generating more GAN)
    """
    fraud_mask = (y == CFG.fraud_label)
    real_fraud_mask = fraud_mask & (flags == REAL)

    x_real = x[real_fraud_mask]
    x_guidance = x[fraud_mask]
    return x_real, x_guidance


def _get_or_fit_gan(
    backend: str,
    x_real_fraud: np.ndarray,
    x_guidance_pool: Optional[np.ndarray],
    cache_key: str,
):
    if CFG.gan_cache_enabled and cache_key in _GAN_CACHE:
        print(f"✅ Using cached GAN: {cache_key[:10]}")
        return _GAN_CACHE[cache_key]

    print(f"🔄 Training GAN: {cache_key[:10]} (backend={backend})")

    if backend == "smotified":
        gan = SMOTifiedGANMinority()
        gan.fit_real_minority(x_real_fraud, X_guidance=x_guidance_pool)
    else:
        gan = CTGANMinority()
        gan.fit_real_minority(x_real_fraud)

    if CFG.gan_cache_enabled:
        # bounded cache
        if len(_GAN_CACHE) >= getattr(CFG, "gan_cache_max_models", 8):
            _GAN_CACHE.pop(next(iter(_GAN_CACHE)))
        _GAN_CACHE[cache_key] = gan

    return gan


def _gan_generate_to_target(
    x: np.ndarray,
    y: np.ndarray,
    flags: Optional[np.ndarray],
    target_percentage: float,
    cache_tag: str = "",
):
    """
    Adds GAN fraud until (x,y) reaches target_percentage.
    Uses Option B split: discriminator trains on real-fraud only; generator is guided by guidance pool.
    """
    flags = _ensure_flags(y, flags)

    n_needed = deficit_to_target_percent(y, target_percentage)
    if n_needed <= 0:
        return x, y, flags

    x_real, x_guidance = _split_real_and_guidance_fraud(x, y, flags)
    if len(x_real) < 5:
        # too few real fraud samples to train any GAN reliably
        return x, y, flags

    backend = getattr(CFG, "gan_backend", "ctgan")

    # Cache key: depends on real fraud (always), and guidance pool (optional)
    key_parts = [backend, _hash_array(x_real), str(target_percentage), cache_tag]
    if getattr(CFG, "gan_cache_include_guidance_hash", True) and x_guidance is not None and len(x_guidance) > 0:
        key_parts.append(_hash_array(x_guidance))
    cache_key = "_".join([p for p in key_parts if p])

    gan = _get_or_fit_gan(backend, x_real, x_guidance, cache_key)

    if backend == "smotified":
        xg = gan.generate(n_needed, X_guidance=x_guidance)
    else:
        xg = gan.generate(n_needed)

    yg = np.full(n_needed, CFG.fraud_label, dtype=int)

    x2, y2, flags2 = _append(x, y, flags, xg, yg, GAN_SYN)
    return x2, y2, flags2


def _clean_tomek(x, y, flags):
    x_c, y_c, keep_idx = apply_tomek(x, y, return_indices=True)
    flags_c = flags[keep_idx]
    _record_cleaning("tomek", y, flags, y_c, flags_c)
    return x_c, y_c, flags_c


def _clean_enn(x, y, flags):
    x_c, y_c, keep_idx = apply_enn(x, y, return_indices=True)
    flags_c = flags[keep_idx]
    _record_cleaning("enn", y, flags, y_c, flags_c)
    return x_c, y_c, flags_c


# =========================================================
# PIPELINES — Basics
# =========================================================
def baseline(x, y):
    flags = np.full(len(y), REAL, dtype=int)
    return x, y, flags


def smote_only(x, y):
    flags = np.full(len(y), REAL, dtype=int)
    xs, ys = smote_new(x, y, target_fraud_percentage=CFG.target_fraud_percentage)
    x2, y2, flags2 = _append(x, y, flags, xs, ys, SMOTE_SYN)
    return x2, y2, flags2


def gan_only(x, y):
    flags = np.full(len(y), REAL, dtype=int)
    x2, y2, flags2 = _gan_generate_to_target(
        x, y, flags, target_percentage=CFG.target_fraud_percentage, cache_tag="gan_only"
    )
    return x2, y2, flags2


def union(x, y):
    """
    UNION = (SMOTE to smote_UNION%) + (GAN to gan_UNION%), then top-up to target if needed.
    """
    flags = np.full(len(y), REAL, dtype=int)

    # SMOTE part
    xs, ys = smote_new(x, y, target_fraud_percentage=CFG.smote_UNION_fraud_percentage)
    x1, y1, flags1 = _append(x, y, flags, xs, ys, SMOTE_SYN)

    # GAN part (guided by real+SMOTE pool now)
    x2, y2, flags2 = _gan_generate_to_target(
        x1, y1, flags1, target_percentage=CFG.gan_UNION_fraud_percentage, cache_tag="union_gan"
    )

    # Ensure final reaches overall target for fair comparison
    x3, y3, flags3 = _gan_generate_to_target(
        x2, y2, flags2, target_percentage=CFG.target_fraud_percentage, cache_tag="union_topup"
    )
    return x3, y3, flags3


def smote_gan(x, y):
    """
    SMOTE -> GAN (Option B)
    GAN discriminator real = real-fraud only.
    GAN guidance pool = fraud(real + SMOTE fraud).
    """
    flags = np.full(len(y), REAL, dtype=int)

    xs, ys = smote_new(x, y, target_fraud_percentage=CFG.smote_fraud_percentage)
    x1, y1, flags1 = _append(x, y, flags, xs, ys, SMOTE_SYN)

    x2, y2, flags2 = _gan_generate_to_target(
        x1, y1, flags1, target_percentage=CFG.target_fraud_percentage, cache_tag="smote_gan"
    )
    return x2, y2, flags2


def gan_smote(x, y):
    """
    GAN -> SMOTE
    """
    flags = np.full(len(y), REAL, dtype=int)

    # First reach gan_fraud_percentage using GAN only (guidance pool = real fraud only)
    x1, y1, flags1 = _gan_generate_to_target(
        x, y, flags, target_percentage=CFG.gan_fraud_percentage, cache_tag="gan_smote_stage1"
    )

    # Then SMOTE top up to target
    xs, ys = smote_new(x1, y1, target_fraud_percentage=CFG.target_fraud_percentage)
    x2, y2, flags2 = _append(x1, y1, flags1, xs, ys, SMOTE_SYN)
    return x2, y2, flags2


# =========================================================
# PIPELINES — Tomek_Cleaning (all combos)
# =========================================================
def tomek_smote(x, y):
    flags = np.full(len(y), REAL, dtype=int)
    x1, y1, flags1 = _clean_tomek(x, y, flags)
    xs, ys = smote_new(x1, y1, target_fraud_percentage=CFG.target_fraud_percentage)
    x2, y2, flags2 = _append(x1, y1, flags1, xs, ys, SMOTE_SYN)
    return x2, y2, flags2


def tomek_gan(x, y):
    flags = np.full(len(y), REAL, dtype=int)
    x1, y1, flags1 = _clean_tomek(x, y, flags)
    x2, y2, flags2 = _gan_generate_to_target(
        x1, y1, flags1, target_percentage=CFG.target_fraud_percentage, cache_tag="tomek_gan"
    )
    return x2, y2, flags2


def smote_tomek(x, y):
    flags = np.full(len(y), REAL, dtype=int)
    xs, ys = smote_new(x, y, target_fraud_percentage=CFG.target_fraud_percentage)
    x1, y1, flags1 = _append(x, y, flags, xs, ys, SMOTE_SYN)
    x2, y2, flags2 = _clean_tomek(x1, y1, flags1)
    return x2, y2, flags2


def gan_tomek(x, y):
    flags = np.full(len(y), REAL, dtype=int)
    x1, y1, flags1 = _gan_generate_to_target(
        x, y, flags, target_percentage=CFG.target_fraud_percentage, cache_tag="gan_tomek"
    )
    x2, y2, flags2 = _clean_tomek(x1, y1, flags1)
    return x2, y2, flags2


def smote_gan_tomek(x, y):
    x1, y1, f1 = smote_gan(x, y)
    x2, y2, f2 = _clean_tomek(x1, y1, f1)
    return x2, y2, f2


def gan_smote_tomek(x, y):
    x1, y1, f1 = gan_smote(x, y)
    x2, y2, f2 = _clean_tomek(x1, y1, f1)
    return x2, y2, f2


def smote_tomek_gan(x, y):
    """SMOTE to the intermediate target, Tomek cleaning, then GAN to the final target."""
    flags = np.full(len(y), REAL, dtype=int)

    # 1) SMOTE to intermediate target (4%) — leaves room for GAN
    xs, ys = smote_new(x, y, target_fraud_percentage=CFG.smote_fraud_percentage)
    x1, y1, f1 = _append(x, y, flags, xs, ys, SMOTE_SYN)

    # 2) Tomek cleans boundary noise
    x2, y2, f2 = _clean_tomek(x1, y1, f1)

    # 3) GAN tops up to final target (10%)
    x3, y3, f3 = _gan_generate_to_target(
        x2, y2, f2,
        target_percentage=CFG.target_fraud_percentage,

        cache_tag="smote_tomek_gan"
    )
    return x3, y3, f3

def tomek_smote_gan(x, y):
    """Tomek cleaning, SMOTE to the intermediate target, then GAN to the final target."""
    flags = np.full(len(y), REAL, dtype=int)

    # 1) Tomek cleaning on real data
    x1, y1, f1 = _clean_tomek(x, y, flags)

    # 2) SMOTE to intermediate target (4%) — leaves room for GAN
    xs, ys = smote_new(x1, y1, target_fraud_percentage=CFG.smote_fraud_percentage)
    x2, y2, f2 = _append(x1, y1, f1, xs, ys, SMOTE_SYN)

    # 3) GAN tops up to final target (10%)
    x3, y3, f3 = _gan_generate_to_target(
        x2, y2, f2,
        target_percentage=CFG.target_fraud_percentage,

        cache_tag="tomek_smote_gan"
    )
    return x3, y3, f3

def tomek_gan_smote(x, y):
    """Tomek cleaning, GAN to the intermediate target, then SMOTE to the final target."""
    flags = np.full(len(y), REAL, dtype=int)

    # 1) Tomek cleaning on real data
    x1, y1, f1 = _clean_tomek(x, y, flags)

    # 2) GAN to intermediate — leaves room for SMOTE
    x2, y2, f2 = _gan_generate_to_target(
        x1, y1, f1,
        target_percentage=CFG.gan_fraud_percentage,

        cache_tag="tomek_gan_smote_stage1"
    )

    # 3) SMOTE tops up to final target
    xs, ys = smote_new(x2, y2, target_fraud_percentage=CFG.target_fraud_percentage)
    x3, y3, f3 = _append(x2, y2, f2, xs, ys, SMOTE_SYN)
    return x3, y3, f3


# =========================================================
# PIPELINES — ENN_Cleaning (all combos)
# =========================================================
def enn_smote(x, y):
    flags = np.full(len(y), REAL, dtype=int)
    x1, y1, f1 = _clean_enn(x, y, flags)
    xs, ys = smote_new(x1, y1, target_fraud_percentage=CFG.target_fraud_percentage)
    x2, y2, f2 = _append(x1, y1, f1, xs, ys, SMOTE_SYN)
    return x2, y2, f2


def enn_gan(x, y):
    flags = np.full(len(y), REAL, dtype=int)
    x1, y1, f1 = _clean_enn(x, y, flags)
    x2, y2, f2 = _gan_generate_to_target(
        x1, y1, f1, target_percentage=CFG.target_fraud_percentage, cache_tag="enn_gan"
    )
    return x2, y2, f2


def smote_enn(x, y):
    flags = np.full(len(y), REAL, dtype=int)
    xs, ys = smote_new(x, y, target_fraud_percentage=CFG.target_fraud_percentage)
    x1, y1, f1 = _append(x, y, flags, xs, ys, SMOTE_SYN)
    x2, y2, f2 = _clean_enn(x1, y1, f1)
    return x2, y2, f2


def gan_enn(x, y):
    flags = np.full(len(y), REAL, dtype=int)
    x1, y1, f1 = _gan_generate_to_target(
        x, y, flags, target_percentage=CFG.target_fraud_percentage, cache_tag="gan_enn"
    )
    x2, y2, f2 = _clean_enn(x1, y1, f1)
    return x2, y2, f2


def smote_gan_enn(x, y):
    x1, y1, f1 = smote_gan(x, y)
    x2, y2, f2 = _clean_enn(x1, y1, f1)
    return x2, y2, f2


def gan_smote_enn(x, y):
    x1, y1, f1 = gan_smote(x, y)
    x2, y2, f2 = _clean_enn(x1, y1, f1)
    return x2, y2, f2


def smote_enn_gan(x, y):
    """SMOTE to the intermediate target, ENN cleaning, then GAN to the final target."""
    flags = np.full(len(y), REAL, dtype=int)

    # 1) SMOTE to intermediate target (4%) — leaves room for GAN
    xs, ys = smote_new(x, y, target_fraud_percentage=CFG.smote_fraud_percentage)
    x1, y1, f1 = _append(x, y, flags, xs, ys, SMOTE_SYN)

    # 2) ENN cleans boundary SMOTE synthetics
    x2, y2, f2 = _clean_enn(x1, y1, f1)

    # 3) GAN tops up to final target (10%)
    x3, y3, f3 = _gan_generate_to_target(
        x2, y2, f2,
        target_percentage=CFG.target_fraud_percentage,

        cache_tag="smote_enn_gan"
    )
    return x3, y3, f3

def enn_smote_gan(x, y):
    """ENN cleaning, SMOTE to the intermediate target, then GAN to the final target."""
    flags = np.full(len(y), REAL, dtype=int)

    # 1) ENN on real data only
    x1, y1, f1 = _clean_enn(x, y, flags)

    # 2) SMOTE to intermediate target (4%) — leaves room for GAN
    xs, ys = smote_new(x1, y1, target_fraud_percentage=CFG.smote_fraud_percentage)
    x2, y2, f2 = _append(x1, y1, f1, xs, ys, SMOTE_SYN)

    # 3) GAN tops up to final target (10%)
    x3, y3, f3 = _gan_generate_to_target(
        x2, y2, f2,
        target_percentage=CFG.target_fraud_percentage,

        cache_tag="enn_smote_gan"
    )
    return x3, y3, f3

def enn_gan_smote(x, y):
    """ENN cleaning, GAN to the intermediate target, then SMOTE to the final target."""
    flags = np.full(len(y), REAL, dtype=int)

    # 1) ENN on real data
    x1, y1, f1 = _clean_enn(x, y, flags)

    # 2) GAN to intermediate — leaves room for SMOTE
    x2, y2, f2 = _gan_generate_to_target(
        x1, y1, f1,
        target_percentage=CFG.gan_fraud_percentage,

        cache_tag="enn_gan_smote_stage1"
    )

    # 3) SMOTE tops up to final target
    xs, ys = smote_new(x2, y2, target_fraud_percentage=CFG.target_fraud_percentage)
    x3, y3, f3 = _append(x2, y2, f2, xs, ys, SMOTE_SYN)
    return x3, y3, f3


def gan_enn_smote(x, y):
    """GAN to the intermediate target, ENN cleaning, then SMOTE to the final target."""
    flags = np.full(len(y), REAL, dtype=int)

    # 1) GAN to intermediate — leaves room for SMOTE
    x1, y1, f1 = _gan_generate_to_target(
        x, y, flags,
        target_percentage=CFG.gan_fraud_percentage,

        cache_tag="gan_enn_smote_stage1"
    )

    # 2) ENN cleans boundary noise
    x2, y2, f2 = _clean_enn(x1, y1, f1)

    # 3) SMOTE tops up to final target
    xs, ys = smote_new(x2, y2, target_fraud_percentage=CFG.target_fraud_percentage)
    x3, y3, f3 = _append(x2, y2, f2, xs, ys, SMOTE_SYN)
    return x3, y3, f3

# =========================================================
# PIPELINES — Cluster + Cleaning + GAN
# Notes:
# - Cluster-SMOTE happens FIRST to reach CFG.smote_fraud_percentage (intermediate),
#   then cleaning (Tomek/ENN), then GAN tops-up to CFG.target_fraud_percentage.
# - Flags are preserved: REAL stays REAL, SMOTE synthetic is SMOTE_SYN, GAN synthetic is GAN_SYN.
# =========================================================

def _cluster_smote_wrapper(x, y, target_pct: float):
    """Distribute the global SMOTE budget across K-means clusters."""
    # 0) Compute global deficit FIRST — how many total synthetics to add
    n_total_needed = deficit_to_target_percent(y, target_pct)
    if n_total_needed <= 0:
        # Already at or above target — nothing to do
        return (
            np.empty((0, x.shape[1]), dtype=float),
            np.empty((0,), dtype=int),
        )

    # 1) cluster all points
    labels = kmeans_cluster(
        x,
        n_clusters=getattr(CFG, "kmeans_k", 8),
        random_state=CFG.random_state
    )

    xs, ys, _ = smote_per_cluster(
        x, y, labels,
        target_fraud_percentage=target_pct,
        random_state=CFG.random_state,
        n_total_to_add=n_total_needed,
    )
    return xs, ys
    
# -------------------------
# Cluster pipelines
# -------------------------

def cluster_smote_gan(x, y):
    """
    Cluster-SMOTE -> GAN top-up (NO Tomek / NO ENN).
    - Step 1: Cluster-SMOTE to reach CFG.smote_fraud_percentage (intermediate)
    - Step 2: GAN top-up to reach CFG.target_fraud_percentage (final)
    """

    flags = np.full(len(y), REAL, dtype=int)

    # 1) Cluster-SMOTE
    xs, ys = _cluster_smote_wrapper(
        x, y, target_pct=CFG.smote_fraud_percentage
    )
    x1, y1, f1 = _append(x, y, flags, xs, ys, SMOTE_SYN)

    # 2) GAN top-up to final target
    x2, y2, f2 = _gan_generate_to_target(
        x1, y1, f1,
        target_percentage=CFG.target_fraud_percentage,

        cache_tag="cluster_smote_gan"
    )
    return x2, y2, f2

def cluster_gan_smote(x, y):
    """
    GAN -> Cluster-SMOTE (cluster-based SMOTE as the top-up step).
    Uses cluster-based SMOTE after GAN generation.

    - GAN to CFG.gan_fraud_percentage (intermediate)
    - Cluster-SMOTE to CFG.target_fraud_percentage (final)
    """
    flags = np.full(len(y), REAL, dtype=int)

    # 1) GAN to intermediate
    x1, y1, f1 = _gan_generate_to_target(
        x, y, flags,
        target_percentage=CFG.gan_fraud_percentage,

        cache_tag="cluster_gan_smote_stage1"
    )

    # 2) Cluster-SMOTE top-up to final target
    xs, ys = _cluster_smote_wrapper(
        x1, y1, target_pct=CFG.target_fraud_percentage
    )
    x2, y2, f2 = _append(x1, y1, f1, xs, ys, SMOTE_SYN)
    return x2, y2, f2

# -------------------------
# Tomek + Cluster pipelines
# -------------------------

def cluster_smote_tomek_gan(x, y):
    """Cluster-SMOTE -> Tomek cleaning -> GAN top-up."""
    flags = np.full(len(y), REAL, dtype=int)

    xs, ys = _cluster_smote_wrapper(x, y, target_pct=CFG.smote_fraud_percentage)
    x1, y1, f1 = _append(x, y, flags, xs, ys, SMOTE_SYN)

    x2, y2, f2 = _clean_tomek(x1, y1, f1)

    x3, y3, f3 = _gan_generate_to_target(
        x2, y2, f2, target_percentage=CFG.target_fraud_percentage,
        cache_tag="cluster_smote_tomek_gan"
    )
    return x3, y3, f3


def cluster_tomek_smote_gan(x, y):
    """Tomek cleaning -> Cluster-SMOTE -> GAN top-up."""
    flags = np.full(len(y), REAL, dtype=int)

    x1, y1, f1 = _clean_tomek(x, y, flags)

    xs, ys = _cluster_smote_wrapper(x1, y1, target_pct=CFG.smote_fraud_percentage)
    x2, y2, f2 = _append(x1, y1, f1, xs, ys, SMOTE_SYN)

    x3, y3, f3 = _gan_generate_to_target(
        x2, y2, f2, target_percentage=CFG.target_fraud_percentage,
        cache_tag="cluster_tomek_smote_gan"
    )
    return x3, y3, f3


# -------------------------
# ENN + Cluster pipelines
# -------------------------

def cluster_smote_enn_gan(x, y):
    """Cluster-SMOTE -> ENN cleaning -> GAN top-up."""
    flags = np.full(len(y), REAL, dtype=int)

    xs, ys = _cluster_smote_wrapper(x, y, target_pct=CFG.smote_fraud_percentage)
    x1, y1, f1 = _append(x, y, flags, xs, ys, SMOTE_SYN)

    x2, y2, f2 = _clean_enn(x1, y1, f1)

    x3, y3, f3 = _gan_generate_to_target(
        x2, y2, f2, target_percentage=CFG.target_fraud_percentage,
        cache_tag="cluster_smote_enn_gan"
    )
    return x3, y3, f3


def cluster_enn_smote_gan(x, y):
    """ENN cleaning -> Cluster-SMOTE -> GAN top-up."""
    flags = np.full(len(y), REAL, dtype=int)

    x1, y1, f1 = _clean_enn(x, y, flags)

    xs, ys = _cluster_smote_wrapper(x1, y1, target_pct=CFG.smote_fraud_percentage)
    x2, y2, f2 = _append(x1, y1, f1, xs, ys, SMOTE_SYN)

    x3, y3, f3 = _gan_generate_to_target(
        x2, y2, f2, target_percentage=CFG.target_fraud_percentage,
        cache_tag="cluster_enn_smote_gan"
    )
    return x3, y3, f3

def cluster_smote_gan_enn(x, y):
    """
    Cluster-SMOTE -> GAN top-up -> ENN cleaning (clean at the END).
    """
    x1, y1, f1 = cluster_smote_gan(x, y)
    x2, y2, f2 = _clean_enn(x1, y1, f1)
    return x2, y2, f2

def cluster_gan_smote_enn(x, y):
    """
    GAN -> Cluster-SMOTE -> ENN cleaning (clean at the END).
    """
    x1, y1, f1 = cluster_gan_smote(x, y)
    x2, y2, f2 = _clean_enn(x1, y1, f1)
    return x2, y2, f2

    
    
def cluster_gan_enn_smote(x, y):
    """GAN to the intermediate target, ENN, then cluster-based SMOTE to the final target."""
    flags = np.full(len(y), REAL, dtype=int)

    # 1) GAN to intermediate — leaves room for Cluster-SMOTE
    x1, y1, f1 = _gan_generate_to_target(
        x, y, flags,
        target_percentage=CFG.gan_fraud_percentage,

        cache_tag="cluster_gan_enn_smote_stage1"
    )

    # 2) ENN cleans boundary noise
    x2, y2, f2 = _clean_enn(x1, y1, f1)

    # 3) Cluster-SMOTE tops up to final target
    xs, ys = _cluster_smote_wrapper(
        x2, y2, target_pct=CFG.target_fraud_percentage
    )
    x3, y3, f3 = _append(x2, y2, f2, xs, ys, SMOTE_SYN)
    return x3, y3, f3
    
def cluster_enn_gan_smote(x, y):
    """ENN, GAN to the intermediate target, then cluster-based SMOTE to the final target."""
    flags = np.full(len(y), REAL, dtype=int)

    # 1) ENN on real data (no synthetics yet)
    x1, y1, f1 = _clean_enn(x, y, flags)

    # 2) GAN to intermediate — leaves room for Cluster-SMOTE
    x2, y2, f2 = _gan_generate_to_target(
        x1, y1, f1,
        target_percentage=CFG.gan_fraud_percentage,

        cache_tag="cluster_enn_gan_smote_stage1"
    )

    # 3) Cluster-SMOTE tops up to final target
    xs, ys = _cluster_smote_wrapper(
        x2, y2, target_pct=CFG.target_fraud_percentage
    )
    x3, y3, f3 = _append(x2, y2, f2, xs, ys, SMOTE_SYN)
    return x3, y3, f3
    


# =========================================================
# Registry used by run.py
# =========================================================
def get_all_pipelines() -> Dict[str, Any]:
    """Return the 35 configurations evaluated in the paper."""
    return {
        # Basics
        "baseline": baseline,
        "smote_only": smote_only,
        "gan_only": gan_only,
        "union": union,
        "smote_gan": smote_gan,
        "gan_smote": gan_smote,

        # Tomek_Cleaning
        "tomek_smote": tomek_smote,
        "tomek_gan": tomek_gan,
        "smote_tomek": smote_tomek,
        "gan_tomek": gan_tomek,
        "smote_gan_tomek": smote_gan_tomek,
        "gan_smote_tomek": gan_smote_tomek,
        "smote_tomek_gan": smote_tomek_gan,
        "tomek_smote_gan": tomek_smote_gan,
        "tomek_gan_smote": tomek_gan_smote,

        # ENN_Cleaning
        "enn_smote": enn_smote,
        "enn_gan": enn_gan,
        "smote_enn": smote_enn,
        "gan_enn": gan_enn,
        "smote_gan_enn": smote_gan_enn,
        "gan_smote_enn": gan_smote_enn,
        "gan_enn_smote": gan_enn_smote,
        "smote_enn_gan": smote_enn_gan,
        "enn_smote_gan": enn_smote_gan,
        "enn_gan_smote": enn_gan_smote,

        # Cluster pipelines
        "cluster_smote_gan": cluster_smote_gan,
        "cluster_gan_smote": cluster_gan_smote,
        "cluster_smote_tomek_gan": cluster_smote_tomek_gan,
        "cluster_tomek_smote_gan": cluster_tomek_smote_gan,
        "cluster_smote_enn_gan": cluster_smote_enn_gan,
        "cluster_enn_smote_gan": cluster_enn_smote_gan,
        "cluster_enn_gan_smote": cluster_enn_gan_smote,
        "cluster_smote_gan_enn": cluster_smote_gan_enn,
        "cluster_gan_smote_enn": cluster_gan_smote_enn,
        "cluster_gan_enn_smote": cluster_gan_enn_smote,
    }
