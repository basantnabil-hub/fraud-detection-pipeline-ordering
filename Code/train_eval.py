"""Model training, evaluation metrics, threshold analysis, and training-history reporting."""

import math, numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score, 
                           precision_score, recall_score, confusion_matrix,
                           balanced_accuracy_score)
from classifiers import get_classifier
from config import CFG
import pandas as pd

# ============================================
# METRIC CALCULATIONS
# ============================================

def recall_at_k(y_true: np.ndarray, scores: np.ndarray, k: float = 0.005) -> float:
    """Recall at top k% predictions"""
    n = max(1, int(len(scores) * k))
    idx = np.argsort(scores)[::-1][:n]
    positives = (y_true == CFG.fraud_label).sum()
    return float((y_true[idx] == CFG.fraud_label).sum() / max(1, positives))

def gmean(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Geometric mean of sensitivity and specificity"""
    tp = ((y_true == 1) & (y_pred == 1)).sum()
    fn = ((y_true == 1) & (y_pred == 0)).sum()
    tn = ((y_true == 0) & (y_pred == 0)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    return float(math.sqrt(max(0.0, sens * spec)))

def calculate_all_confusion_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    """Calculate ALL confusion matrix derived metrics"""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    total = tp + fp + fn + tn
    
    # Basic confusion matrix metrics
    metrics = {
        'TP': int(tp),
        'FP': int(fp),
        'TN': int(tn),
        'FN': int(fn),
        'Confusion_Matrix': cm.tolist()
    }
    
    # Accuracy metrics
    metrics.update({
        'Accuracy': (tp + tn) / total if total > 0 else 0,
        'Balanced_Accuracy': balanced_accuracy_score(y_true, y_pred),
    })
    
    # Fraud class metrics (positive class)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision_pos = tp / (tp + fp) if (tp + fp) > 0 else 0
    
    metrics.update({
        'Sensitivity': sensitivity,  # Same as Recall_pos
        'Precision_pos': precision_pos,
        'F1_pos': 2 * (precision_pos * sensitivity) / (precision_pos + sensitivity) if (precision_pos + sensitivity) > 0 else 0,
    })
    
    # Legit class metrics (negative class)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value
    
    metrics.update({
        'Specificity': specificity,
        'NPV': npv,
    })
    
    # Rate metrics
    metrics.update({
        'FPR': fp / (fp + tn) if (fp + tn) > 0 else 0,  # False Positive Rate
        'FNR': fn / (fn + tp) if (fn + tp) > 0 else 0,  # False Negative Rate
        'FDR': fp / (fp + tp) if (fp + tp) > 0 else 0,  # False Discovery Rate
        'FOR': fn / (fn + tn) if (fn + tn) > 0 else 0,  # False Omission Rate
    })
    
    # Composite metrics
    mcc_numerator = (tp * tn) - (fp * fn)
    mcc_denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    metrics['MCC'] = mcc_numerator / mcc_denominator if mcc_denominator > 0 else 0
    
    # Youden's J statistic
    metrics['Youden_J'] = sensitivity + specificity - 1
    
    return metrics

def calculate_business_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                              fraud_amount=None, investigation_cost=None):
    """Calculate business impact metrics"""
    
    # Use config values if not provided
    if fraud_amount is None:
        fraud_amount = CFG.fraud_amount
    if investigation_cost is None:
        investigation_cost = CFG.investigation_cost
        
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Financial calculations
    fraud_prevented_value = tp * fraud_amount
    investigation_costs = fp * investigation_cost
    missed_fraud_losses = fn * fraud_amount
    
    net_profit = fraud_prevented_value - investigation_costs - missed_fraud_losses
    roi = (net_profit / (investigation_costs + 1e-10)) * 100  # Avoid division by zero
    
    return {
        'Fraud_Prevented_Value': fraud_prevented_value,
        'Investigation_Costs': investigation_costs,
        'Missed_Fraud_Losses': missed_fraud_losses,
        'Net_Profit': net_profit,
        'ROI_Percent': roi,
        'Fraud_Amount_Assumption': fraud_amount,
        'Investigation_Cost_Assumption': investigation_cost
    }

def calculate_threshold_analysis(y_true: np.ndarray, y_prob: np.ndarray, fraud_amount=500, investigation_cost=50):
    """Calculate metrics at different decision thresholds."""
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    results = []
    
    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        
        # Basic metrics
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # Business metrics
        fraud_prevented = tp * fraud_amount
        investigation_costs = fp * investigation_cost
        missed_fraud = fn * fraud_amount
        net_profit = fraud_prevented - investigation_costs - missed_fraud
        roi = (net_profit / (investigation_costs + 1e-10)) * 100
        
        results.append({
            'threshold': threshold,
            'TP': int(tp),
            'FP': int(fp),
            'FN': int(fn),
            'TN': int(tn),
            'recall': float(recall),
            'precision': float(precision),
            'f1': float(f1),
            'net_profit': float(net_profit),
            'roi': float(roi),
            'fraud_prevented': float(fraud_prevented),
            'investigation_costs': float(investigation_costs),
            'false_positives': int(fp)
        })
    
    # Find optimal thresholds
    df = pd.DataFrame(results)
    
    # Threshold for max F1
    max_f1_idx = df['f1'].idxmax()
    threshold_max_f1 = df.loc[max_f1_idx]
    
    # Threshold for max net profit
    max_profit_idx = df['net_profit'].idxmax()
    threshold_max_profit = df.loc[max_profit_idx]
    
    # Threshold for max recall (fraud detection)
    max_recall_idx = df['recall'].idxmax()
    threshold_max_recall = df.loc[max_recall_idx]
    
    return {
        'threshold_analysis': results,
        'optimal_thresholds': {
            'max_f1': threshold_max_f1.to_dict(),
            'max_profit': threshold_max_profit.to_dict(),
            'max_recall': threshold_max_recall.to_dict()
        },
        'default_threshold_0.5': df[df['threshold'] == 0.5].iloc[0].to_dict() if 0.5 in df['threshold'].values else None
    }

# ============================================
# ✅ EPOCH TRACKING CLASS
# ============================================

class EpochTracker:
    """Track training details for each epoch"""
    
    def __init__(self):
        self.epochs_data = []
        self.start_time = None
        
    def start_training(self):
        """Start tracking training"""
        self.start_time = pd.Timestamp.now()
        
    def add_epoch(self, epoch_num, samples_processed, loss, accuracy, 
                  val_loss=None, val_accuracy=None, lr=None):
        """Add epoch details"""
        epoch_data = {
            'epoch': epoch_num,
            'timestamp': pd.Timestamp.now().isoformat(),
            'samples_processed': samples_processed,
            'cumulative_samples': sum([e['samples_processed'] for e in self.epochs_data]) + samples_processed,
            'loss': float(loss),
            'accuracy': float(accuracy),
            'time_elapsed_seconds': (pd.Timestamp.now() - self.start_time).total_seconds() if self.start_time else 0
        }
        
        if val_loss is not None:
            epoch_data['val_loss'] = float(val_loss)
        if val_accuracy is not None:
            epoch_data['val_accuracy'] = float(val_accuracy)
        if lr is not None:
            epoch_data['learning_rate'] = float(lr)
            
        self.epochs_data.append(epoch_data)
        
    def get_summary(self):
        """Get training summary"""
        if not self.epochs_data:
            return {}
            
        last_epoch = self.epochs_data[-1]
        return {
            'total_epochs': len(self.epochs_data),
            'final_loss': last_epoch['loss'],
            'final_accuracy': last_epoch['accuracy'],
            'total_samples_processed': last_epoch['cumulative_samples'],
            'total_training_time_seconds': last_epoch['time_elapsed_seconds'],
            'avg_loss': np.mean([e['loss'] for e in self.epochs_data]),
            'avg_accuracy': np.mean([e['accuracy'] for e in self.epochs_data]),
        }
    
    
    def detect_convergence(self):
        """Detect if model has converged"""
        if len(self.epochs_data) < 10:
            return "Not enough epochs"
            
        last_5_losses = [e['loss'] for e in self.epochs_data[-5:]]
        loss_std = np.std(last_5_losses)
        
        if loss_std < 0.001:
            return "Converged (stable loss)"
        elif loss_std < 0.01:
            return "Nearly converged"
        else:
            return "Still training"

# ============================================
# TRAINING AND EVALUATION
# ============================================


def fit_and_score(x_train, y_train, x_test, y_test, clf_name, epoch_tracker=None):
    """Train the selected classifier and return predictions, metrics, and training history."""
    clf_name_l = clf_name.lower()
    factory = get_classifier(clf_name)

    # Initialize classifier
    if clf_name_l in ["nn", "cnn1d"]:
        clf = factory(x_train.shape[1])
    else:
        clf = factory

    # Start epoch tracking if provided
    if epoch_tracker:
        epoch_tracker.start_training()
    
    # Train classifier with epoch tracking if it's a neural network
    if clf_name_l in ["nn", "cnn1d"] and epoch_tracker:
        # Read the training settings for the selected network.
        if clf_name_l == "nn":
            _epochs = int(getattr(CFG, "nn_epochs", 100))
            _batch  = int(getattr(CFG, "nn_batch_size", 128))
        else:  # cnn1d
            _epochs = int(getattr(CFG, "cnn_epochs", 25))
            _batch  = int(getattr(CFG, "cnn_batch", 256))

        # Train model
        history = clf.fit(
            x_train, y_train,
            validation_split=CFG.nn_validation_split,
            epochs=_epochs,
            batch_size=_batch,
            verbose=0
        )

        # --------- ROBUST HISTORY EXTRACTION ----------
        # 3 possible cases:
        # 1) clf.fit() returned a History object
        # 2) clf.fit() returned self, and real history is in clf.history
        # 3) clf.fit() returned a dict-like history

        # Prefer the attribute on the classifier if it exists
        history_container = getattr(clf, "history", None)
        if history_container is None:
            history_container = history  # fallback to what fit() returned

        # Now unwrap until we get the dict with keys 'loss', 'accuracy', etc.
        # Keras History objects have a `.history` attribute that is a dict.
        base = history_container
        if isinstance(base, dict):
            history_dict = base
        else:
            # Iteratively go through `.history` until we hit a dict
            # e.g. NN -> (has .history -> History) -> (has .history -> dict)
            while hasattr(base, "history"):
                base = base.history
            history_dict = base  # should now be a dict

        # Safety check
        if not isinstance(history_dict, dict) or "loss" not in history_dict:
            print("⚠ Could not read training history correctly; skipping epoch tracking.")
        else:
            n_epochs = len(history_dict["loss"])
            acc_list = history_dict.get("accuracy", [0.0] * n_epochs)
            val_loss_list = history_dict.get("val_loss", [None] * n_epochs)
            val_acc_list = history_dict.get("val_accuracy", [None] * n_epochs)

            for epoch in range(n_epochs):
                samples = len(x_train) * _batch
                loss = float(history_dict["loss"][epoch])
                acc = float(acc_list[epoch]) if acc_list[epoch] is not None else 0.0
                val_loss = (
                    float(val_loss_list[epoch])
                    if val_loss_list[epoch] is not None
                    else None
                )
                val_acc = (
                    float(val_acc_list[epoch])
                    if val_acc_list[epoch] is not None
                    else None
                )

                epoch_tracker.add_epoch(
                    epoch + 1,
                    samples,
                    loss,
                    acc,
                    val_loss,
                    val_acc,
                )
    else:
        # Standard training for non-NN classifiers
        clf.fit(x_train, y_train)

    # --- Get predictions and probabilities ---
    if hasattr(clf, "predict_proba"):
        proba_output = clf.predict_proba(x_test)
        if proba_output.ndim == 2 and proba_output.shape[1] == 2:
            prob = proba_output[:, 1]
        else:
            prob = proba_output.ravel()
    elif hasattr(clf, "decision_function"):
        z = clf.decision_function(x_test)
        prob = (z - z.min()) / (z.max() - z.min() + 1e-12)
    else:
        prob = clf.predict(x_test).astype(float)

    # Use threshold from config
    threshold = CFG.default_threshold
    pred = (prob >= threshold).astype(int)

    # --- Calculate ALL metrics ---
    metrics = {
        "classifier": clf_name,
        "used_threshold": float(threshold),
        
        # Primary evaluation metrics.
        "AUC_PR":  float(average_precision_score(y_test, prob)),
        "AUC_ROC": float(roc_auc_score(y_test, prob)),
        "Precision_pos": float(precision_score(y_test, pred, pos_label=CFG.fraud_label, zero_division=0)),
        "Recall_pos":    float(recall_score(y_test, pred, pos_label=CFG.fraud_label, zero_division=0)),
        "F1_pos":        float(f1_score(y_test, pred, pos_label=CFG.fraud_label, zero_division=0)),
        "Recall@0.5%":   float(recall_at_k(y_test, prob, 0.005)),
        "GMean":         float(gmean(y_test, pred)),
        "n_train":       int(len(y_train)),
        "n_test":        int(len(y_test)),
        
        # Data statistics
        "train_fraud_count": int(np.sum(y_train == CFG.fraud_label)),
        "train_legit_count": int(np.sum(y_train != CFG.fraud_label)),
        "test_fraud_count": int(np.sum(y_test == CFG.fraud_label)),
        "test_legit_count": int(np.sum(y_test != CFG.fraud_label)),
        "train_fraud_percent": float(np.sum(y_train == CFG.fraud_label) / len(y_train) * 100),
        "test_fraud_percent": float(np.sum(y_test == CFG.fraud_label) / len(y_test) * 100),
    }

    # Add confusion matrix metrics
    confusion_metrics = calculate_all_confusion_metrics(y_test, pred)
    metrics.update(confusion_metrics)
    
    # Add business metrics
    business_metrics = calculate_business_metrics(y_test, pred)
    metrics.update(business_metrics)
        
    # ============================================
    # THRESHOLD ANALYSIS
    # ============================================
    
    # Evaluate the fixed threshold grid.
    threshold_results = calculate_threshold_analysis(y_test, prob)
    
    # Add to metrics
    metrics.update({
        'threshold_analysis': threshold_results['threshold_analysis'],
        'optimal_thresholds': threshold_results['optimal_thresholds'],
        'default_threshold': threshold_results['default_threshold_0.5']
    })


    # Also add average FP for operational metric
    cm = confusion_matrix(y_test, pred)
    tn, fp, fn, tp = cm.ravel()
    metrics['false_positives'] = int(fp)
    metrics['false_positive_rate'] = float(fp / (fp + tn) if (fp + tn) > 0 else 0)  

  
    # Add epoch summary if available
    if epoch_tracker:
        epoch_summary = epoch_tracker.get_summary()
        metrics.update({
            'total_epochs': epoch_summary.get('total_epochs', 0),
            'final_loss': epoch_summary.get('final_loss', 0),
            'final_accuracy': epoch_summary.get('final_accuracy', 0),
            'convergence_status': epoch_tracker.detect_convergence(),
        })

    
    return {
        'metrics': metrics,
        'y_pred': pred,
        'y_prob': prob,
        'classifier': clf_name,
        'epoch_tracker': epoch_tracker,
        'training_samples': len(y_train),
        'test_samples': len(y_test)
    }


def synthetic_quality_eval(
    X_aug,
    y_aug,
    is_generated,
    x_test,
    y_test,
    fraud_label: int,
    clf_name: str = "xgb",
    seed: int = 42,
    max_features: int = 30,
):
    """
    Synthetic data quality evaluation:
      1) TSTR: train on (real majority + synthetic minority), test on real test
      2) TRTR: train on real-only, test on real test
      3) KS similarity: real-fraud vs synthetic-fraud distributions
      4) Gap: TSTR - TRTR
    Returns JSON-safe dict (no NaN).
    """
    import numpy as np

    def safe_float(x):
        try:
            if x is None:
                return None
            x = float(x)
            if np.isnan(x) or np.isinf(x):
                return None
            return x
        except Exception:
            return None

    def pick_metric(metrics: dict, candidates):
        for k in candidates:
            if k in metrics and metrics[k] is not None:
                return safe_float(metrics[k])
        return None

    X_aug = np.asarray(X_aug)
    y_aug = np.asarray(y_aug).astype(int)
    is_generated = np.asarray(is_generated).astype(int)

    REAL_FLAG = 0  # REAL=0, SMOTE_SYN=1, GAN_SYN=2

    real_mask = (is_generated == REAL_FLAG)
    syn_mask = ~real_mask

    real_legit_mask = real_mask & (y_aug != fraud_label)
    real_fraud_mask = real_mask & (y_aug == fraud_label)
    syn_fraud_mask  = syn_mask  & (y_aug == fraud_label)

    out = {
        "counts": {
            "real_total": int(real_mask.sum()),
            "real_legit": int(real_legit_mask.sum()),
            "real_fraud": int(real_fraud_mask.sum()),
            "syn_total": int(syn_mask.sum()),
            "syn_fraud": int(syn_fraud_mask.sum()),
        }
    }

    # -----------------------------
    # 1) TSTR
    # -----------------------------
    if syn_fraud_mask.sum() == 0 or real_legit_mask.sum() == 0:
        out["tstr"] = {"skipped": True, "reason": "No synthetic fraud or no real majority for TSTR."}
    else:
        X_tstr = np.vstack([X_aug[real_legit_mask], X_aug[syn_fraud_mask]])
        y_tstr = np.concatenate([y_aug[real_legit_mask], y_aug[syn_fraud_mask]])

        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(y_tstr))
        X_tstr, y_tstr = X_tstr[idx], y_tstr[idx]

        res_tstr = fit_and_score(X_tstr, y_tstr, x_test, y_test, clf_name=clf_name)
        m = res_tstr.get("metrics", {}) or {}

        out["tstr"] = {
            "skipped": False,
            "key_metrics": {
                "f1":        pick_metric(m, ["F1_pos", "f1", "F1_Score"]),
                "auc_pr":    pick_metric(m, ["AUC_PR", "auc_pr", "PR_AUC"]),
                "auc_roc":   pick_metric(m, ["AUC_ROC", "auc_roc", "ROC_AUC"]),
                "recall":    pick_metric(m, ["Recall_pos", "recall", "Recall"]),
                "precision": pick_metric(m, ["Precision_pos", "precision", "Precision"]),
            },
        }

    # -----------------------------
    # 2) TRTR
    # -----------------------------
    if real_mask.sum() == 0:
        out["trtr"] = {"skipped": True, "reason": "No real samples found (unexpected)."}
    else:
        X_trtr = X_aug[real_mask]
        y_trtr = y_aug[real_mask]

        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(y_trtr))
        X_trtr, y_trtr = X_trtr[idx], y_trtr[idx]

        res_trtr = fit_and_score(X_trtr, y_trtr, x_test, y_test, clf_name=clf_name)
        m = res_trtr.get("metrics", {}) or {}

        out["trtr"] = {
            "skipped": False,
            "key_metrics": {
                "f1":        pick_metric(m, ["F1_pos", "f1", "F1_Score"]),
                "auc_pr":    pick_metric(m, ["AUC_PR", "auc_pr", "PR_AUC"]),
                "auc_roc":   pick_metric(m, ["AUC_ROC", "auc_roc", "ROC_AUC"]),
                "recall":    pick_metric(m, ["Recall_pos", "recall", "Recall"]),
                "precision": pick_metric(m, ["Precision_pos", "precision", "Precision"]),
            },
        }

    # -----------------------------
    # 3) KS similarity
    # -----------------------------
    out["ks"] = {"skipped": True, "reason": "Not enough samples or scipy unavailable."}
    if real_fraud_mask.sum() >= 5 and syn_fraud_mask.sum() >= 5:
        try:
            from scipy.stats import ks_2samp

            n_feat = X_aug.shape[1]
            mfeat = min(max_features, n_feat)

            ks_stats, ks_pvals = [], []
            for j in range(mfeat):
                r = X_aug[real_fraud_mask, j]
                s = X_aug[syn_fraud_mask, j]
                stat, pval = ks_2samp(r, s)
                ks_stats.append(float(stat))
                ks_pvals.append(float(pval))

            out["ks"] = {
                "skipped": False,
                "features_tested": int(mfeat),
                "ks_mean": float(np.mean(ks_stats)),
                "ks_median": float(np.median(ks_stats)),
                "pval_mean": float(np.mean(ks_pvals)),
                "pval_median": float(np.median(ks_pvals)),
            }
        except Exception as e:
            out["ks"] = {"skipped": True, "reason": f"KS failed: {str(e)}"}

    # -----------------------------
    # 4) Gap (TSTR - TRTR)
    # -----------------------------
    if (not out.get("tstr", {}).get("skipped", True)) and (not out.get("trtr", {}).get("skipped", True)):
        t = out["tstr"]["key_metrics"]
        r = out["trtr"]["key_metrics"]
        out["gap"] = {
            "f1_gap":      safe_float((t["f1"] or 0) - (r["f1"] or 0)) if (t["f1"] is not None and r["f1"] is not None) else None,
            "auc_pr_gap":  safe_float((t["auc_pr"] or 0) - (r["auc_pr"] or 0)) if (t["auc_pr"] is not None and r["auc_pr"] is not None) else None,
            "auc_roc_gap": safe_float((t["auc_roc"] or 0) - (r["auc_roc"] or 0)) if (t["auc_roc"] is not None and r["auc_roc"] is not None) else None,
        }

    return out


# ============================================
# ✅ MAIN EXECUTION GUARD
# ============================================

if __name__ == "__main__":
    # Display module capabilities.
    print("✅ train_eval.py loaded successfully")
    print("📊 Includes:", 
          "✓ All confusion matrix metrics (TP/FP/TN/FN)",
          "✓ Business impact calculations",
          "✓ Epoch tracking for neural networks",
          "✓ Comprehensive reporting",
          sep="\n  ")