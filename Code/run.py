"""Run fraud-detection experiments and save metrics, plots, and reports."""

# ============================================
# 📦 SECTION 1: BASIC IMPORTS & ENVIRONMENT CHECK
# ============================================

import os
import argparse
import sys
import json 
import time
import gc
import warnings
import traceback
import math
from datetime import datetime
from pathlib import Path
from textwrap import fill
from typing import Dict, List, Any, Optional
from collections import defaultdict
import io
from contextlib import redirect_stdout


# ============================================
# ⚙ Execution Timer
# ============================================

class ExecutionTimer:
    """Track execution times for various components."""
    
    def __init__(self):
        self.start_time = time.time()
        self.timings = {
            'total_start': time.time(),
            'per_technique': defaultdict(list),
            'per_batch': defaultdict(list),
            'per_run': [],
            'current_technique_start': None,
            'current_batch_start': None
        }
    
    def start_technique(self, technique_name: str):
        """Start timing a specific technique."""
        self.timings['current_technique_start'] = time.time()
        self.current_technique = technique_name
    
    def end_technique(self):
        """End timing for current technique."""
        if self.timings['current_technique_start']:
            elapsed = time.time() - self.timings['current_technique_start']
            self.timings['per_technique'][self.current_technique].append(elapsed)
            self.timings['current_technique_start'] = None
    
    def start_batch(self, batch_name: str):
        """Start timing a batch."""
        self.timings['current_batch_start'] = time.time()
        self.current_batch = batch_name
    
    def end_batch(self):
        """End timing for current batch."""
        if self.timings['current_batch_start']:
            elapsed = time.time() - self.timings['current_batch_start']
            self.timings['per_batch'][self.current_batch].append(elapsed)
            self.timings['current_batch_start'] = None
    
    def record_run(self, run_time: float):
        """Record execution time for a single run."""
        self.timings['per_run'].append(run_time)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get comprehensive timing summary."""
        total_time = time.time() - self.timings['total_start']
        
        summary = {
            'total_execution_time_seconds': total_time,
            'total_execution_time_minutes': total_time / 60,
            'total_execution_time_hours': total_time / 3600,
            
            'per_technique_summary': {},
            'per_batch_summary': {},
            'per_run_summary': {}
        }
        
        # Per technique summary
        for technique, times in self.timings['per_technique'].items():
            if times:
                summary['per_technique_summary'][technique] = {
                    'total_time_seconds': sum(times),
                    'average_time_seconds': np.mean(times),
                    'min_time_seconds': np.min(times),
                    'max_time_seconds': np.max(times),
                    'std_time_seconds': np.std(times) if len(times) > 1 else 0,
                    'count': len(times)
                }
        
        # Per batch summary
        for batch, times in self.timings['per_batch'].items():
            if times:
                summary['per_batch_summary'][batch] = {
                    'total_time_seconds': sum(times),
                    'average_time_seconds': np.mean(times),
                    'min_time_seconds': np.min(times),
                    'max_time_seconds': np.max(times),
                    'std_time_seconds': np.std(times) if len(times) > 1 else 0,
                    'count': len(times)
                }
        
        # Per run summary
        if self.timings['per_run']:
            times = self.timings['per_run']
            summary['per_run_summary'] = {
                'average_time_seconds': np.mean(times),
                'median_time_seconds': np.median(times),
                'min_time_seconds': np.min(times),
                'max_time_seconds': np.max(times),
                'std_time_seconds': np.std(times) if len(times) > 1 else 0,
                'total_runs': len(times),
                'total_time_all_runs_seconds': sum(times)
            }
        
        return summary
    
    def print_summary(self):
        """Print timing summary to console."""
        summary = self.get_summary()
        
        print("\n" + "="*80)
        print("⏱  EXECUTION TIMING SUMMARY")
        print("="*80)
        
        print(f"\n📊 TOTAL EXECUTION TIME:")
        print(f"   • {summary['total_execution_time_seconds']:.1f} seconds")
        print(f"   • {summary['total_execution_time_minutes']:.1f} minutes")
        print(f"   • {summary['total_execution_time_hours']:.2f} hours")
        
        if 'per_run_summary' in summary and summary['per_run_summary']:
            run_summary = summary['per_run_summary']
            print(f"\n🏃 PER RUN (Average):")
            print(f"   • {run_summary['average_time_seconds']:.1f} seconds per run")
            print(f"   • {run_summary['average_time_seconds']/60:.1f} minutes per run")
            print(f"   • Min: {run_summary['min_time_seconds']:.1f}s, Max: {run_summary['max_time_seconds']:.1f}s")
            print(f"   • Total runs: {run_summary['total_runs']}")
        
        if summary['per_technique_summary']:
            print(f"\n🔧 PER TECHNIQUE:")
            for technique, tech_summary in summary['per_technique_summary'].items():
                print(f"   • {technique}: {tech_summary['average_time_seconds']:.1f}s avg "
                      f"({tech_summary['count']} repetition groups, total: {tech_summary['total_time_seconds']/60:.1f}min)")
        
        if summary['per_batch_summary']:
            print(f"\n📦 PER BATCH:")
            for batch, batch_summary in summary['per_batch_summary'].items():
                print(f"   • {batch}: {batch_summary['total_time_seconds']/60:.1f}min "
                      f"({batch_summary['count']} batch executions)")
        
        # Calculate efficiency
        if 'per_run_summary' in summary and summary['per_run_summary']:
            total_runs_time = summary['per_run_summary']['total_time_all_runs_seconds']
            overhead = summary['total_execution_time_seconds'] - total_runs_time
            efficiency = (total_runs_time / summary['total_execution_time_seconds']) * 100
            
            print(f"\n⚡ EFFICIENCY ANALYSIS:")
            print(f"   • Pure execution time: {total_runs_time/60:.1f} minutes")
            print(f"   • Overhead time: {overhead/60:.1f} minutes")
            print(f"   • Efficiency: {efficiency:.1f}%")
        
        print("="*80)

# ============================================
# ⚙ CONFIGURATION - CHANGE REPETITIONS HERE
# ============================================

NUM_REPETITIONS = 5
RUN_SEEDS = [42, 456, 2566, 1011, 9842]

# ============================================================
# CLASSIFIER SELECTION  (FNN = 2nd classifier, RF = 3rd classifier)
# ------------------------------------------------------------
# Two ways to choose in Google Colab:
#   (A) OVERRIDE VARIABLE (no menu): set CLASSIFIER_CHOICE below to one of
#         'xgb'    -> XGBoost only
#         'nn'     -> Feed-forward Neural Network (FNN) only
#         'rf'     -> Random Forest only
#         'both'   -> XGBoost + FNN            (kept for backward compatibility)
#         'xgb_rf' -> XGBoost + Random Forest
#         'nn_rf'  -> FNN + Random Forest
#         'all'    -> XGBoost + FNN + Random Forest
#       Leave it as None to be ASKED interactively (menu) at run time.
#   (B) INTERACTIVE MENU: keep CLASSIFIER_CHOICE = None and a 1-7 menu appears.
CLASSIFIER_CHOICE = None     # set by the model prompt at run time (interactive_setup)

# ============================================================
# INTERACTIVE SETUP — dataset / model / batch / timestamp
# ------------------------------------------------------------
# Replaces hand-editing CLASSIFIER_CHOICE and FIXED_BATCH_NAME each run.
# Folder name = {dataset}_{batch_token}_{model}_full[_{timestamp}]
#   e.g. creditcard_custom_batch_xgboost_full
# Model tokens match the EXISTING folders (xgboost / RF / nn) so prior results
# accumulate; BAF is a fresh dataset so its folders are new either way.
# Requires the BAF integration in config.py / data_prep.py (CFG.dataset switch).
# ============================================================
# dataset key -> (CFG.dataset value, folder label, data path)
_DATASET_MAP = {
    "1": ("ulb", "creditcard", "/content/creditcard.csv"),
    "2": ("baf", "baf",        "/content/Base.csv"),
}
# model key -> (CLASSIFIER_CHOICE value, folder label)
_MODEL_MAP = {
    "1": ("xgb", "xgboost"),
    "2": ("rf",  "RF"),
    "3": ("nn",  "nn"),
}

def _build_output_suffix(batch_choice: int, model_label: str, add_timestamp: bool) -> str:
    """Folder SUFFIX only — the runner prepends the dataset label itself."""
    batch_token = "custom_batch" if batch_choice == 5 else f"batch{batch_choice}"
    suffix = f"{batch_token}_{model_label}_full"
    if add_timestamp:
        suffix += "_" + datetime.now().strftime("%Y%m%d_%H%M")
    return suffix

def interactive_setup():
    """Ask dataset, model, batch, timestamp; wire CFG + CLASSIFIER_CHOICE.
    Return the selection, or None when the user chooses to exit."""
    global CLASSIFIER_CHOICE
    from config import CFG

    # 1) DATASET
    print("\n📂 SELECT DATASET:")
    print("   1. creditcard  (ULB / Kaggle — primary)")
    print("   2. baf         (Bank Account Fraud — robustness)")
    d = input("📝 Dataset (1-2) [default 1]: ").strip() or "1"
    cfg_dataset, dataset_label, data_path = _DATASET_MAP.get(d, _DATASET_MAP["1"])
    CFG.dataset = cfg_dataset
    CFG.dataset_label = dataset_label
    if cfg_dataset == "ulb":
        CFG.data_path = data_path
    else:
        CFG.baf_data_path = data_path
    print(f"   ✅ Dataset: {dataset_label}  (CFG.dataset='{cfg_dataset}')")

    # 2) MODEL (single model per run -> single folder)
    print("\n🧠 SELECT MODEL:")
    print("   1. XGBoost")
    print("   2. Random Forest")
    print("   3. FNN (Feed-forward Neural Network)")
    m = input("📝 Model (1-3) [default 1]: ").strip() or "1"
    clf_choice, model_label = _MODEL_MAP.get(m, _MODEL_MAP["1"])
    CLASSIFIER_CHOICE = clf_choice
    print(f"   ✅ Model: {model_label}  (classifier='{clf_choice}')")

    # 3) BATCH
    print("\n📦 SELECT BATCH:")
    for number, (label, names) in PIPELINE_BATCHES.items():
        print(f"\n   {number}. {label.replace('_', ' ')} ({len(names)} pipelines)")
        print(fill(', '.join(names), width=88, initial_indent='      ',
                   subsequent_indent='      ', break_long_words=False,
                   break_on_hyphens=False))
    print("\n   5. Custom — choose pipeline names from the groups above")
    print("   0. Exit")

    while True:
        raw_batch = input("\n📝 Batch (1-5, or 0 to exit) [default 5]: ").strip() or "5"
        if raw_batch.lower() in ('0', 'exit', 'quit', 'q'):
            return None
        if raw_batch in ('1', '2', '3', '4', '5'):
            batch_choice = int(raw_batch)
            break
        print(f"Batch '{raw_batch}' does not exist. Enter 1-5, or 0 to exit.")

    custom_pipelines = None
    if batch_choice == 5:
        while True:
            raw = input("📝 Custom pipelines (comma-separated, 'all', or 'exit') [default all]: ").strip()
            if raw.lower() in ('0', 'exit', 'quit', 'q'):
                return None
            if raw.lower() in ("all", ""):
                custom_pipelines = list(VAR_FUNCS.keys())
            else:
                custom_pipelines = list(dict.fromkeys(p.strip() for p in raw.split(",") if p.strip()))
            try:
                validate_pipeline_names(custom_pipelines)
            except ValueError as error:
                print(f"\n{error}")
                print("Enter the pipeline names again, or type 'exit' to stop.")
                continue
            break

    # 4) Optional timestamp suffix.
    ts = input("\n🕒 Append timestamp to folder name? (y/n) [default n]: ").strip().lower()
    add_timestamp = ts in ("y", "yes")

    output_suffix = _build_output_suffix(batch_choice, model_label, add_timestamp)
    print(f"\n📁 Output folder will be: {dataset_label}_{output_suffix}")
    return batch_choice, output_suffix, custom_pipelines

_CLASSIFIER_MAP = {
    'xgb':    ['xgb'],
    'nn':     ['nn'],
    'rf':     ['rf'],
    'both':   ['xgb', 'nn'],          # backward-compatible alias (XGBoost + FNN)
    'xgb_nn': ['xgb', 'nn'],
    'xgb_rf': ['xgb', 'rf'],
    'nn_rf':  ['nn', 'rf'],
    'rf_xgb': ['xgb', 'rf'],          # friendly reverse aliases
    'rf_nn':  ['nn', 'rf'],
    'nn_xgb': ['xgb', 'nn'],
    'all':    ['xgb', 'nn', 'rf'],    # XGBoost + FNN + Random Forest
}

def resolve_classifiers(choice):
    """Map a choice string to a list of classifier names.
    Accepted: 'xgb','nn','rf','both','xgb_nn','xgb_rf','nn_rf','all' (and reverse aliases).
    Returns None when choice is None (caller should fall back to the menu / default)."""
    if choice is None:
        return None
    key = str(choice).strip().lower()
    if key not in _CLASSIFIER_MAP:
        print(f"⚠  Unknown CLASSIFIER_CHOICE '{choice}'. Falling back to 'xgb'.")
        return ['xgb']
    return list(_CLASSIFIER_MAP[key])


# Check if we're in Colab
try:
    from google.colab import drive
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

print("\n" + "="*80)
print(f"🎓 FRAUD-DETECTION EXPERIMENT RUNNER - {NUM_REPETITIONS} REPETITIONS")
print("="*80)


# ============================================
# MOUNT DRIVE (COLAB ONLY)
# ============================================

if IN_COLAB:
    print("\n🔗 Mounting Google Drive...")
    try:
        drive.mount('/content/drive', force_remount=False)
        print("✅ Google Drive mounted successfully")
    except Exception as e:
        print(f"⚠  Drive mount issue: {e}")
    
# Install dependencies in a separate notebook cell before importing this module.
# Restart the session after installation so loaded modules match installed files.

# ============================================
# 📦 IMPORT ALL MODULES
# ============================================

print("\n📚 Importing all modules...")

# Suppress warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# Import experiment modules.
try:
    from config import CFG
    from data_prep import load_data, split_and_scale, ensure_outdir
    from classifiers import get_classifier
    from train_eval import fit_and_score, EpochTracker, synthetic_quality_eval
    from pipelines import get_all_pipelines, collect_cleaning_stats

    
    REAL = 0
    SMOTE_SYN = 1
    GAN_SYN = 2


    VAR_FUNCS = get_all_pipelines()
    PIPELINE_BATCHES = {
        1: ("Basics", [name for name in VAR_FUNCS
                       if not name.startswith("cluster_") and "tomek" not in name and "enn" not in name]),
        2: ("Tomek_Cleaning", [name for name in VAR_FUNCS
                              if "tomek" in name and not name.startswith("cluster_")]),
        3: ("ENN_Cleaning", [name for name in VAR_FUNCS
                            if "enn" in name and not name.startswith("cluster_")]),
        4: ("Clusters", [name for name in VAR_FUNCS if name.startswith("cluster_")]),
    }
    print(f"✅ Loaded {len(VAR_FUNCS)} paper pipelines (including baseline)")
    
except ImportError as e:
    print(f"\n❌ IMPORT ERROR: {e}")
    print(traceback.format_exc())
    raise


def validate_pipeline_names(names):
    """Reject empty selections and names outside the paper's configuration set."""
    if not names:
        raise ValueError("Select at least one pipeline.")
    unknown = [name for name in names if name not in VAR_FUNCS]
    if unknown:
        raise ValueError(
            f"Pipeline(s) do not exist in the paper set: {', '.join(unknown)}. "
            "Choose names from the pipeline groups."
        )


def pipeline_components(name):
    """Describe execution order; clustering belongs to the SMOTE stage."""
    if name == "baseline":
        return []
    if name == "union":
        return ["SMOTE", "GAN"]
    labels = {"smote": "SMOTE", "gan": "GAN", "tomek": "Tomek", "enn": "ENN"}
    components = [labels[token] for token in name.split("_") if token in labels]
    if name.startswith("cluster_"):
        components[components.index("SMOTE")] = "K-means + SMOTE"
    return components


def latex_escape(value):
    """Escape table text without interpreting it as LaTeX commands."""
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%",
                    "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
                    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "±": r"$\pm$"}
    return "".join(replacements.get(char, char) for char in str(value))

# ============================================
# 🌱 SEED MANAGEMENT FOR REPRODUCIBILITY
# ============================================

def set_all_seeds(seed: int):
    """Set available random seeds at the start of each run."""
    import os
    import random
    import numpy as np
    
    # 1. Basic Python and NumPy (CRITICAL)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    
    # 2. Update CFG.random_state so other modules use it
    try:
        from config import CFG
        CFG.random_state = seed
        print(f"✅ Updated CFG.random_state to: {seed}")
    except:
        pass
    
    # 3. TensorFlow/Keras (for NN)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
        tf.keras.utils.set_random_seed(seed)
        # Enable deterministic operations
        os.environ['TF_DETERMINISTIC_OPS'] = '1'
        os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
        # Force CPU determinism if needed.
        # FIX: threading config can ONLY be set before TF initializes. After the
        # first FNN build, TF is live and these calls raise
        # "Inter op parallelism cannot be modified after initialization",
        # which previously failed every run. Make them best-effort: set once,
        # skip silently thereafter.
        try:
            tf.config.threading.set_inter_op_parallelism_threads(1)
            tf.config.threading.set_intra_op_parallelism_threads(1)
        except (RuntimeError, Exception):
            pass
    except ImportError:
        pass
    
    # 4. For scikit-learn (it uses numpy.random internally)
    # Nothing additional needed
    
    # 5. PyTorch, when available.
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    
    print(f"🌱 ALL SEEDS SET TO: {seed}")
    print(f"🔍 Verification: np.random.random() = {np.random.random():.6f}")
    
# ============================================
# METRICS CALCULATOR
# ============================================

class EnhancedMetricsCalculator:
    """Calculate comprehensive evaluation metrics with bug fixes."""
   
    @staticmethod
    def calculate_all_metrics(y_true, y_pred, y_prob):
        """Calculate fraud-detection evaluation metrics."""
        
        # DEBUG: Check inputs
        print(f"🔍 DEBUG: y_true type: {type(y_true)}, shape: {y_true.shape if hasattr(y_true, 'shape') else 'N/A'}")
        print(f"🔍 DEBUG: y_pred type: {type(y_pred)}, shape: {y_pred.shape if hasattr(y_pred, 'shape') else 'N/A'}")
        
        # Ensure they're numpy arrays and correct types
        y_true = np.array(y_true, dtype=np.float32).flatten()
        y_pred = np.array(y_pred, dtype=np.float32).flatten()
        y_prob = np.array(y_prob, dtype=np.float32).flatten()
        
        # Basic confusion matrix components - CAST TO INT
        TP = int(np.sum((y_true == 1) & (y_pred == 1)))
        TN = int(np.sum((y_true == 0) & (y_pred == 0)))
        FP = int(np.sum((y_true == 0) & (y_pred == 1)))
        FN = int(np.sum((y_true == 1) & (y_pred == 0)))
        
        print(f"🔍 DEBUG: TP={TP}, TN={TN}, FP={FP}, FN={FN}")
        
        # Calculate metrics with safe division - use float() explicitly
        denominator_TP_FN = TP + FN
        denominator_TP_FP = TP + FP
        
        recall = float(TP / denominator_TP_FN) if denominator_TP_FN > 0 else 0.0
        precision = float(TP / denominator_TP_FP) if denominator_TP_FP > 0 else 0.0
        
        denominator_f1 = precision + recall
        f1 = float(2 * precision * recall / denominator_f1) if denominator_f1 > 0 else 0.0
        
        # AUC-PR with error handling
        from sklearn.metrics import precision_recall_curve, auc
        try:
            precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_prob)
            auc_pr = float(auc(recall_curve, precision_curve))
        except:
            auc_pr = 0.0
        
        # Matthews Correlation Coefficient
        from sklearn.metrics import matthews_corrcoef
        try:
            mcc = float(matthews_corrcoef(y_true, y_pred))
        except:
            mcc = 0.0
        
        # Geometric Mean
        sensitivity = recall
        specificity = float(TN / (TN + FP)) if (TN + FP) > 0 else 0.0
        g_mean = float(math.sqrt(sensitivity * specificity)) if sensitivity > 0 and specificity > 0 else 0.0
        
        # Balanced Accuracy
        balanced_acc = float((sensitivity + specificity) / 2)
        
        # F2-Score
        beta = 2
        denominator_f2 = (beta**2 * precision) + recall
        f2 = float((1 + beta**2) * (precision * recall) / denominator_f2) if denominator_f2 > 0 else 0.0
        
        # Business metrics - ensure floats
        fraud_cost_saved = float(TP * 500)
        false_alarm_cost = float(FP * 50)
        missed_fraud_cost = float(FN * 500)
        net_profit = fraud_cost_saved - false_alarm_cost - missed_fraud_cost
        total_cost = false_alarm_cost + missed_fraud_cost
        roi = float((net_profit / total_cost * 100)) if total_cost > 0 else 0.0
        
        # DEBUG: Check final values
        print(f"🔍 DEBUG: Final metrics - Recall: {recall}, Precision: {precision}, F1: {f1}")
        
        # Return ALL values as Python floats (not numpy types)
        return {
            # Basic metrics - explicit float conversion
            'TP': int(TP),
            'TN': int(TN),
            'FP': int(FP),
            'FN': int(FN),
            'Accuracy': float((TP + TN) / (TP + TN + FP + FN)) if (TP + TN + FP + FN) > 0 else 0.0,
            'Recall': float(recall),
            'Precision': float(precision),
            'F1': float(f1),
            'F2': float(f2),
            
            # Advanced metrics
            'AUC_PR': float(auc_pr),
            'MCC': float(mcc),
            'G_Mean': float(g_mean),
            'Balanced_Accuracy': float(balanced_acc),
            
            # Component metrics
            'Sensitivity': float(sensitivity),
            'Specificity': float(specificity),
            
            # Business metrics
            'Fraud_Cost_Saved': float(fraud_cost_saved),
            'False_Alarm_Cost': float(false_alarm_cost),
            'Missed_Fraud_Cost': float(missed_fraud_cost),
            'Net_Profit': float(net_profit),
            'ROI': float(roi)
        }
    
# ============================================
# REPEATED-RUN STATISTICAL SUMMARY
# ============================================

def sample_standard_deviation(values):
    """Return sample SD, or None when fewer than two values are available."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.std(values, ddof=1)) if len(values) > 1 else None


def format_statistic(value, decimals=4):
    """Display unavailable statistics without implying a measured zero."""
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"{value:.{decimals}f}"


class StatisticalAnalyzer:
    """Analyze the configured repetitions."""
    
    def __init__(self, results_dir: Path):
        self.results_dir = results_dir
    
    def calculate_30_run_summary(self, pipeline_name: str, classifier_name: str) -> Dict[str, Any]:
        """Summarize available repeated runs for a pipeline-classifier combination."""
        runs = self._load_all_runs(pipeline_name, classifier_name)
        
        if len(runs) < 1:
            return {"error": f"Insufficient data: {len(runs)} successful runs"}
        
        summary = {
            'pipeline': pipeline_name,
            'classifier': classifier_name,
            'total_runs': NUM_REPETITIONS,
            'successful_runs': len(runs),
            'std_ddof': 1,
            'success_rate': (len(runs) / NUM_REPETITIONS) * 100,
            'analysis_timestamp': datetime.now().isoformat()
        }
        
        # Extract all metrics and sampling stats
        metrics_data = []
        sampling_stats = []
        
        for run in runs:
            if 'metrics' in run:
                # FIX: Convert all metrics to numeric
                metrics_dict = {}
                for key, value in run['metrics'].items():
                    metrics_dict[key] = self._convert_to_numeric(value)
                metrics_data.append(metrics_dict)
            
            if 'sample_origins' in run:
                sampling_stats.append(run['sample_origins'])
        
        if not metrics_data:
            return summary
        
        # Convert to DataFrame
        df = pd.DataFrame(metrics_data)
        
        # FIX: Ensure all columns are numeric before calculations
        numeric_columns = []
        for column in df.columns:
            if column not in ['timestamp']:  # Skip non-numeric columns
                try:
                    df[column] = pd.to_numeric(df[column], errors='coerce')
                    numeric_columns.append(column)
                except:
                    continue
        
        for column in numeric_columns:
            values = df[column].dropna().values
            
            if len(values) > 0:
                # Basic statistics
                summary[f'{column}_mean'] = float(np.mean(values))
                summary[f'{column}_std'] = sample_standard_deviation(values)
                summary[f'{column}_min'] = float(np.min(values))
                summary[f'{column}_max'] = float(np.max(values))
                summary[f'{column}_median'] = float(np.median(values))
                
                # Percentiles
                summary[f'{column}_q25'] = float(np.percentile(values, 25))
                summary[f'{column}_q75'] = float(np.percentile(values, 75))
                
                # Confidence interval (95%)
                if len(values) > 1:
                    sem = stats.sem(values)
                    ci = (stats.t.interval(0.95, len(values)-1,
                                           loc=np.mean(values), scale=sem)
                          if sem > 0 else (np.mean(values), np.mean(values)))
                    summary[f'{column}_ci_lower'] = float(ci[0])
                    summary[f'{column}_ci_upper'] = float(ci[1])
                    summary[f'{column}_ci_width'] = float(ci[1] - ci[0])
        
        # Calculate average sampling statistics (ROBUST: handles old run files with string/bitstring values)
        if sampling_stats:
            sampling_df = pd.DataFrame(sampling_stats)
            numeric_cols = []
        
            for col in sampling_df.columns:
                # Convert weird strings (e.g., '000000...') and numpy types safely
                sampling_df[col] = sampling_df[col].apply(self._convert_to_numeric)
                sampling_df[col] = pd.to_numeric(sampling_df[col], errors='coerce')
                if sampling_df[col].notna().any():
                    numeric_cols.append(col)
        
            for col in numeric_cols:
                values = sampling_df[col].dropna().astype(float).values
                if len(values) == 0:
                    continue
                summary[f'sampling_{col}_mean'] = float(np.mean(values))
                summary[f'sampling_{col}_std'] = sample_standard_deviation(values)
                summary[f'sampling_{col}_total'] = float(np.sum(values))
        
        return summary
    
    def _convert_to_numeric(self, value):
        """Safely convert value to numeric."""
        if value is None:
            return 0.0
        
        # Already numeric
        if isinstance(value, (int, float, np.number)):
            return float(value)
        
        # String handling
        if isinstance(value, str):
            value = value.strip()
            if value == '':
                return 0.0
            try:
                return float(value)
            except (ValueError, TypeError):
                # Check if it's a bitstring representation
                try:
                    # Try to handle binary-like strings
                    return int(value, 2) if set(value) <= {'0', '1'} else 0.0
                except:
                    return 0.0
        
        # For any other type, try conversion
        try:
            return float(value)
        except:
            return 0.0
        
    def _load_all_runs(self, pipeline_name: str, classifier_name: str) -> List[Dict]:
        """Load available runs for a pipeline-classifier combination."""
        runs = []
        pattern = f"{pipeline_name}_{classifier_name}_run_*.json"
    
        # Collect candidate run files.
        files = list(self.results_dir.glob(pattern))
    
        # Extract run numbers and sort
        numbered = []
        prefix = f"{pipeline_name}_{classifier_name}_run_"
        for fp in files:
            name = fp.name
            if not name.startswith(prefix) or not name.endswith(".json"):
                continue
            run_str = name[len(prefix):-len(".json")]
            if run_str.isdigit():
                numbered.append((int(run_str), fp))
    
        numbered.sort(key=lambda x: x[0])
    
        # Match the run numbers used by the resume loop.
        numbered = [(number, path) for number, path in numbered
                    if 1 <= number <= NUM_REPETITIONS]
    
        for run_num, file_path in numbered:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    d = json.load(f)
                if (isinstance(d, dict) and d.get('success')
                        and d.get('pipeline') == pipeline_name
                        and d.get('classifier') == classifier_name):
                    d["_run_num"] = run_num  # helpful for debugging/ordering
                    runs.append(d)
            except (OSError, json.JSONDecodeError):
                # skip corrupted/partial files only
                continue
    
        # Ensure deterministic order
        runs.sort(key=lambda x: x.get("_run_num", 0))
    
        return runs

# ============================================
# 📋 FINAL REPORT GENERATOR FOR THESIS TABLES
# ============================================

class FinalReportGenerator:
    """Generate publication-ready comparison tables."""
    
    def __init__(self, results_dir: Path):
        self.results_dir = results_dir
        
    def generate_thesis_table(self, all_summaries: List[Dict]) -> pd.DataFrame:
        """Create Table 1 for thesis paper."""
        table_data = []
        
        for summary in all_summaries:
            if 'error' in summary:
                continue
                
            # Extract key metrics
            row = {
                'Method': summary.get('pipeline', 'Unknown'),
                'Classifier': summary.get('classifier', 'Unknown'),
                'Recall': f"{summary.get('Recall_mean', 0):.4f} ± {format_statistic(summary.get('Recall_std'), 4)}",
                'Precision': f"{summary.get('Precision_mean', 0):.4f} ± {format_statistic(summary.get('Precision_std'), 4)}",
                'F1-Score': f"{summary.get('F1_mean', 0):.4f} ± {format_statistic(summary.get('F1_std'), 4)}",
                'AUC-PR': f"{summary.get('AUC_PR_mean', 0):.4f} ± {format_statistic(summary.get('AUC_PR_std'), 4)}",
                'MCC': f"{summary.get('MCC_mean', 0):.4f} ± {format_statistic(summary.get('MCC_std'), 4)}",
                'G-Mean': f"{summary.get('G_Mean_mean', 0):.4f} ± {format_statistic(summary.get('G_Mean_std'), 4)}",
                #'Avg_FP': f"{summary.get('sampling_FP_mean', 0):.0f} ± {format_statistic(summary.get('sampling_FP_std'), 0)}",
                'Avg_FP': f"{summary.get('FP_mean', 0):.0f} ± {format_statistic(summary.get('FP_std'), 0)}",
                'Avg_ROI': f"{summary.get('ROI_mean', 0):.1f}% ± {format_statistic(summary.get('ROI_std'), 1)}%",
                'Success_Rate': f"{summary.get('success_rate', 0):.1f}%",
                'N_Runs': summary.get('successful_runs', 0)
            }
            table_data.append(row)
        
        df = pd.DataFrame(table_data)
        
        # Recall is this table's sorting criterion, not an overall ranking.
        if 'Recall' in df.columns:
            # Extract numeric value from string "mean ± std"
            df['Recall_num'] = df['Recall'].apply(lambda x: float(x.split('±')[0].strip()))
            df = df.sort_values('Recall_num', ascending=False)
            df = df.drop('Recall_num', axis=1)
        
        return df
    
    def generate_latex_table(self, df: pd.DataFrame, caption: str = "Performance Comparison") -> str:
        """Generate LaTeX table for thesis paper."""
        latex = "\\begin{table}[htbp]\n"
        latex += "\\centering\n"
        latex += "\\caption{" + latex_escape(caption) + "}\n"
        latex += "\\label{tab:performance_comparison}\n"
        latex += "\\begin{adjustbox}{width=\\textwidth}\n"
        latex += "\\begin{tabular}{" + "l" * (len(df.columns) + 1) + "}\n"
        latex += "\\toprule\n"
        latex += "Rank & " + " & ".join(latex_escape(col) for col in df.columns) + " \\\\\n"
        latex += "\\midrule\n"
        
        for i, (_, row) in enumerate(df.iterrows(), 1):
            row_values = [str(i)] + [latex_escape(row[col]) for col in df.columns]
            latex += " & ".join(row_values) + " \\\\\n"
            
            # Add midrule after top 5
            if i == 5:
                latex += "\\midrule\n"
        
        latex += "\\bottomrule\n"
        latex += "\\end{tabular}\n"
        latex += "\\end{adjustbox}\n"
        latex += "\\end{table}\n"
        
        return latex
    
    def generate_executive_summary(self, df: pd.DataFrame) -> str:
        """Generate executive summary paragraph for thesis."""
        if len(df) == 0:
            return "No data available."
        
        # Get top method
        top_row = df.iloc[0]
        baseline_row = df[(df['Method'] == 'baseline') & (df['Classifier'] == top_row['Classifier'])]
        
        summary = f"""
        **Performance Summary**: The {top_row['Method']} method with {top_row['Classifier']} classifier achieved the highest fraud detection recall of {top_row['Recall'].split('±')[0].strip()} (±{top_row['Recall'].split('±')[1].strip()}) across {top_row['N_Runs']} experimental runs. 

        **Assumed-cost summary**: Precision was {top_row['Precision'].split('±')[0].strip()} and F1 was {top_row['F1-Score'].split('±')[0].strip()}. Estimated ROI under the configured cost assumptions was {top_row['Avg_ROI'].split('±')[0].strip()}; the mean false-positive count was {top_row['Avg_FP'].split('±')[0].strip()} per run.

        **Run summary**: Metrics are reported as mean and standard deviation across {top_row['N_Runs']} runs with different random seeds.
        """
        
        if not baseline_row.empty:
            baseline = baseline_row.iloc[0]
            summary += f"""

        **Baseline comparison**: Baseline recall was {baseline['Recall'].split('±')[0].strip()}, compared with {top_row['Recall'].split('±')[0].strip()} for the selected method.
        """
        
        return summary

# ============================================
# 📈 PUBLICATION-QUALITY PLOT GENERATOR
# ============================================

class ThesisPlotGenerator:
    """Generate publication-quality plots for thesis."""
    
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set publication style
        plt.style.use('seaborn-v0_8-paper')
        self.colors = plt.cm.Set2(np.linspace(0, 1, 10))
    
    def plot_top_performers(self, summary_df: pd.DataFrame, top_n: int = 10):
        """Plot top performing methods with safety checks."""
        
        # Safety check 1: Ensure summary_df is not empty
        if summary_df.empty:
            print("⚠  No data for top performers plot")
            return
        
        # Safety check 2: Ensure we have required columns
        required_cols = ['Recall_mean', 'Recall_std']
        missing_cols = [col for col in required_cols if col not in summary_df.columns]
        
        if missing_cols:
            print(f"⚠  Missing columns for top performers plot: {missing_cols}")
            return
        
        # Safety check 3: Filter out invalid rows
        valid_df = summary_df.dropna(subset=['Recall_mean', 'Recall_std']).copy()
        
        if len(valid_df) == 0:
            print("⚠  No valid data for top performers plot")
            return
        
        # Safety check 4: Adjust top_n if not enough data
        actual_top_n = min(top_n, len(valid_df))
        
        if actual_top_n < 2:
            print(f"⚠  Need at least 2 valid methods, got {actual_top_n}")
            return
        
        # Sort by recall and get top N
        top_df = valid_df.nlargest(actual_top_n, 'Recall_mean').copy()
        
        # Ensure numeric types
        top_df['Recall_mean'] = pd.to_numeric(top_df['Recall_mean'], errors='coerce')
        top_df['Recall_std'] = pd.to_numeric(top_df['Recall_std'], errors='coerce')
        top_df['F1_mean'] = pd.to_numeric(top_df.get('F1_mean', 0), errors='coerce')
        top_df['AUC_PR_mean'] = pd.to_numeric(top_df.get('AUC_PR_mean', 0), errors='coerce')
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        x = np.arange(len(top_df))
        
        # 1. Recall comparison (Most important for fraud detection)
        ax = axes[0]
        try:
            ax.bar(x, top_df['Recall_mean'], 
                        yerr=top_df['Recall_std'], 
                        capsize=5, alpha=0.7, color=self.colors[0])
            ax.set_xticks(x)
            
            # Create labels safely
            labels = []
            for idx, row in top_df.iterrows():
                pipeline = str(row.get('pipeline', 'Unknown'))[:15]
                classifier = str(row.get('classifier', 'Unknown'))
                labels.append(f"{pipeline}\n{classifier}")
            
            ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
            ax.set_ylabel('Recall (Fraud Detection Rate)', fontsize=11, fontweight='bold')
            ax.set_title('Top Methods by Recall', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
        except Exception as e:
            ax.text(0.5, 0.5, f'Recall plot error:\n{str(e)}', 
                ha='center', va='center', transform=ax.transAxes, fontsize=10)
            ax.set_title('Recall Analysis (Error)', fontsize=12, fontweight='bold')
        
        # 2. F1-Score comparison
        ax = axes[1]
        try:
            if 'F1_mean' in top_df.columns and 'F1_std' in top_df.columns:
                ax.bar(x, top_df['F1_mean'], 
                            yerr=top_df['F1_std'], 
                            capsize=5, alpha=0.7, color=self.colors[1])
                ax.set_xticks(x)
                ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
                ax.set_ylabel('F1-Score', fontsize=11, fontweight='bold')
                ax.set_title('F1-Score Comparison', fontsize=12, fontweight='bold')
                ax.grid(True, alpha=0.3, axis='y')
            else:
                ax.text(0.5, 0.5, 'F1-Score data\nnot available', 
                    ha='center', va='center', transform=ax.transAxes, fontsize=12)
                ax.set_title('F1-Score (No Data)', fontsize=12, fontweight='bold')
        except Exception as e:
            ax.text(0.5, 0.5, f'F1 plot error:\n{str(e)}', 
                ha='center', va='center', transform=ax.transAxes, fontsize=10)
            ax.set_title('F1 Analysis (Error)', fontsize=12, fontweight='bold')
        
        # 3. AUC-PR comparison
        ax = axes[2]
        try:
            if 'AUC_PR_mean' in top_df.columns and 'AUC_PR_std' in top_df.columns:
                ax.bar(x, top_df['AUC_PR_mean'], 
                            yerr=top_df['AUC_PR_std'], 
                            capsize=5, alpha=0.7, color=self.colors[2])
                ax.set_xticks(x)
                ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
                ax.set_ylabel('AUC-PR', fontsize=11, fontweight='bold')
                ax.set_title('AUC-PR Comparison', fontsize=12, fontweight='bold')
                ax.grid(True, alpha=0.3, axis='y')
            else:
                ax.text(0.5, 0.5, 'AUC-PR data\nnot available', 
                    ha='center', va='center', transform=ax.transAxes, fontsize=12)
                ax.set_title('AUC-PR (No Data)', fontsize=12, fontweight='bold')
        except Exception as e:
            ax.text(0.5, 0.5, f'AUC-PR plot error:\n{str(e)}', 
                ha='center', va='center', transform=ax.transAxes, fontsize=10)
            ax.set_title('AUC-PR Analysis (Error)', fontsize=12, fontweight='bold')
        
        # 4. MCC comparison (if available) or Balanced Accuracy
        ax = axes[3]
        try:
            # Try MCC first, then Balanced Accuracy, then fallback
            if 'MCC_mean' in top_df.columns and 'MCC_std' in top_df.columns:
                ax.bar(x, top_df['MCC_mean'], 
                            yerr=top_df['MCC_std'], 
                            capsize=5, alpha=0.7, color=self.colors[3])
                metric_name = 'MCC'
            elif 'Balanced_Accuracy_mean' in top_df.columns and 'Balanced_Accuracy_std' in top_df.columns:
                ax.bar(x, top_df['Balanced_Accuracy_mean'], 
                            yerr=top_df['Balanced_Accuracy_std'], 
                            capsize=5, alpha=0.7, color=self.colors[3])
                metric_name = 'Balanced Accuracy'
            elif 'Precision_mean' in top_df.columns and 'Precision_std' in top_df.columns:
                ax.bar(x, top_df['Precision_mean'], 
                            yerr=top_df['Precision_std'], 
                            capsize=5, alpha=0.7, color=self.colors[3])
                metric_name = 'Precision'
            else:
                ax.text(0.5, 0.5, 'No comparison metric\navailable', 
                    ha='center', va='center', transform=ax.transAxes, fontsize=12)
                ax.set_title('Additional Metrics (No Data)', fontsize=12, fontweight='bold')
                metric_name = None
            
            if metric_name:
                ax.set_xticks(x)
                ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
                ax.set_ylabel(metric_name, fontsize=11, fontweight='bold')
                ax.set_title(f'{metric_name} Comparison', fontsize=12, fontweight='bold')
                ax.grid(True, alpha=0.3, axis='y')
                
        except Exception as e:
            ax.text(0.5, 0.5, f'Additional metric plot error:\n{str(e)}', 
                ha='center', va='center', transform=ax.transAxes, fontsize=10)
            ax.set_title('Additional Metrics (Error)', fontsize=12, fontweight='bold')
        
        plt.suptitle(f'Top {actual_top_n} Performing Methods ({NUM_REPETITIONS}-run Average)', 
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        try:
            plt.savefig(self.output_dir / "top_performers_comparison.png", 
                    dpi=300, bbox_inches='tight')
            print(f"✅ Top performers plot saved")
        except Exception as e:
            print(f"⚠  Could not save top performers plot: {e}")
        
        plt.close()    
        
    def plot_threshold_analysis(self, threshold_data: Dict):
        """Plot threshold analysis for optimal decision boundary."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Convert to DataFrame
        df = pd.DataFrame(threshold_data.get('threshold_analysis', []))
        
        if len(df) == 0:
            return
        
        # 1. Recall-Precision curve
        ax = axes[0, 0]
        ax.plot(df['threshold'], df['recall'], 'b-', label='Recall', linewidth=2)
        ax.plot(df['threshold'], df['precision'], 'r-', label='Precision', linewidth=2)
        ax.set_xlabel('Decision Threshold', fontsize=11, fontweight='bold')
        ax.set_ylabel('Score', fontsize=11, fontweight='bold')
        ax.set_title('Recall vs Precision by Threshold', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Mark default threshold
        ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, label='Default (0.5)')
        
        # 2. F1-Score by threshold
        ax = axes[0, 1]
        ax.plot(df['threshold'], df['f1'], 'g-', linewidth=2)
        ax.set_xlabel('Decision Threshold', fontsize=11, fontweight='bold')
        ax.set_ylabel('F1-Score', fontsize=11, fontweight='bold')
        ax.set_title('F1-Score by Threshold', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Mark optimal F1
        max_f1_idx = df['f1'].idxmax()
        ax.axvline(x=df.loc[max_f1_idx, 'threshold'], color='green', linestyle='--', 
                label=f'Optimal F1 ({df.loc[max_f1_idx, "threshold"]:.2f})')
        
        # 3. Business metrics
        ax = axes[1, 0]
        ax.plot(df['threshold'], df['net_profit'], 'b-', label='Net Profit', linewidth=2)
        ax.plot(df['threshold'], df['roi'], 'r--', label='ROI (%)', linewidth=2)
        ax.set_xlabel('Decision Threshold', fontsize=11, fontweight='bold')
        ax.set_ylabel('Value ($)', fontsize=11, fontweight='bold')
        ax.set_title('Business Impact by Threshold', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 4. Operational metrics (FP/FN)
        ax = axes[1, 1]
        ax.plot(df['threshold'], df['false_positives'], 'r-', label='False Positives', linewidth=2)
        ax.plot(df['threshold'], df['FN'], 'b-', label='False Negatives', linewidth=2)
        ax.set_xlabel('Decision Threshold', fontsize=11, fontweight='bold')
        ax.set_ylabel('Count', fontsize=11, fontweight='bold')
        ax.set_title('Operational Metrics by Threshold', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.suptitle('Threshold Analysis for Optimal Decision Boundary', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(self.output_dir / "threshold_analysis.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    def create_hybrids_comparison_table(self, summary_df: pd.DataFrame, output_dir: Path = None):
        """Create a comparison table specifically for hybrid methods."""
        if summary_df.empty:
            print("⚠  No data for hybrids comparison table")
            return
        
        # Use provided output_dir or default to self.output_dir
        reports_dir = output_dir if output_dir else self.output_dir
        
        hybrid_mask = summary_df['pipeline'].map(lambda name: len(pipeline_components(name)) > 1)
        hybrid_df = summary_df[hybrid_mask].copy()
        
        if hybrid_df.empty:
            print("⚠  No hybrid methods found for comparison")
            return
        
        # Sort by recall
        hybrid_df = hybrid_df.sort_values('Recall_mean', ascending=False)
        
        # Create a clean comparison table
        comparison_data = []
        
        for idx, row in hybrid_df.iterrows():
            # Extract method components
            pipeline = str(row.get('pipeline', 'Unknown'))
            classifier = str(row.get('classifier', 'Unknown'))
            
            components = pipeline_components(pipeline)
            method_type = ' → '.join(components)
            if pipeline == 'union':
                method_type += ' (sequential union)'
            
            comparison_data.append({
                'Pipeline': pipeline,
                'Classifier': classifier.upper(),
                'Method Type': method_type,
                'Recall': f"{row.get('Recall_mean', 0):.4f} ± {format_statistic(row.get('Recall_std'), 4)}",
                'Precision': f"{row.get('Precision_mean', 0):.4f}",
                'F1-Score': f"{row.get('F1_mean', 0):.4f}",
                'AUC-PR': f"{row.get('AUC_PR_mean', 0):.4f}",
                'Complexity': len(components) + int(pipeline.startswith('cluster_')),
                'Samples Added': int(row.get('sampling_TOTAL_ADDED_mean', 0)) if 'sampling_TOTAL_ADDED_mean' in row else 'N/A'
            })
        
        # Convert to DataFrame
        comparison_df = pd.DataFrame(comparison_data)
        
        # Save to CSV
        table_path = reports_dir / "hybrids_comparison_table.csv"
        comparison_df.to_csv(table_path, index=False)
        
        # Also create a LaTeX table for thesis
        latex_path = reports_dir / "hybrids_comparison_table.tex"
        
        latex_table = r"""
    \begin{table}[htbp]
    \centering
    \caption{Comparison of Hybrid Sampling Methods for Fraud Detection}
    \label{tab:hybrids_comparison}
    \begin{tabular}{llccccc}
    \toprule
    \textbf{Pipeline} & \textbf{Classifier} & \textbf{Recall} & \textbf{Precision} & \textbf{F1-Score} & \textbf{AUC-PR} & \textbf{Complexity} \\
    \midrule
    """
        
        for idx, row in enumerate(comparison_data):
            if idx >= 10:  # Limit to top 10 for LaTeX table
                break
                
            values = [row[key] for key in ('Pipeline', 'Classifier', 'Recall', 'Precision', 'F1-Score', 'AUC-PR', 'Complexity')]
            latex_table += ' & '.join(latex_escape(value) for value in values) + " \\\\\n"
        
        latex_table += r"""\bottomrule
    \end{tabular}
    \end{table}
    """
        
        with open(latex_path, 'w') as f:
            f.write(latex_table)
        
        print(f"✅ Hybrids comparison table saved to:")
        print(f"   CSV: {table_path}")
        print(f"   LaTeX: {latex_path}")
        
        # Print a summary to console
        print("\n🔬 HYBRIDS COMPARISON SUMMARY:")
        print("="*80)
        
        for i, row in enumerate(comparison_data[:5], 1):
            print(f"{i}. {row['Pipeline']} + {row['Classifier']}")
            print(f"   Type: {row['Method Type']}")
            print(f"   Recall: {row['Recall']}")
            print(f"   F1: {row['F1-Score']}, Complexity: {row['Complexity']} techniques")
            print()
        
        return comparison_df

    
# ============================================
# EXPERIMENT RUNNER
# ============================================

class Enhanced30RepRunner:
    """Run experiments and generate reports."""
    
    def __init__(self, output_dir: str = "thesis_experiments_enhanced", classifiers=None):
        # Setup output directories
        if IN_COLAB and os.path.exists('/content/drive/MyDrive'):
            base_output = Path('/content/drive/MyDrive/Colab Notebooks/thesis_experiments')
        else:
            base_output = Path('/content' if IN_COLAB else '.') / 'thesis_experiments'
        
        # Get dataset name for the folder prefix: prefer CFG.dataset_label
        # (set by interactive_setup) so BAF -> "baf" instead of the CSV stem "Base".
        dataset_stem = getattr(CFG, "dataset_label", Path(str(CFG.data_path)).stem.lower())
        self.output_dir = base_output / f"{dataset_stem}_{output_dir}"
        ensure_outdir(str(self.output_dir))
                    
        # Create subdirectories
        self.dirs = {
            'runs': self.output_dir / "individual_runs",
            'stats': self.output_dir / "statistics",
            'plots': self.output_dir / "plots",
            'reports': self.output_dir / "reports",
            'console': self.output_dir / "console_outputs"
        }
        
        for dir_path in self.dirs.values():
            dir_path.mkdir(exist_ok=True, parents=True)
        
        # Initialize components
        self.analyzer = StatisticalAnalyzer(self.dirs['runs'])
        self.plotter = ThesisPlotGenerator(self.dirs['plots'])
        self.metrics_calculator = EnhancedMetricsCalculator()
        
        # Load pipelines and classifiers
        self.all_pipelines = VAR_FUNCS
        # Classifier list resolution order:
        #   1) explicit `classifiers=[...]` passed by the caller, else
        #   2) the CLASSIFIER_CHOICE override / menu result, else
        #   3) safe default ['xgb'].
        # (FNN is 'nn'; set CLASSIFIER_CHOICE='both' to run XGBoost + FNN.)
        self.all_classifiers = (
            list(classifiers) if classifiers
            else (resolve_classifiers(CLASSIFIER_CHOICE) or ['xgb'])
        )
        print(f"🧠 Active classifier(s): {self.all_classifiers}")

        
        # Initialize timer
        self.timer = ExecutionTimer()
        
        # Load data
        print("\n📥 Loading dataset...")
        self.X_full, self.y_full = load_data(CFG.data_path)
        
        # Tracking
        self.all_summaries = []
        self.best_methods = []
        self.worst_methods = []
        self.baseline_performance = {}
        
        print(f"\n✅ Dataset loaded: {len(self.X_full):,} samples")
        print(f"   Fraud rate: {np.sum(self.y_full == CFG.fraud_label)/len(self.y_full)*100:.4f}%")
        print(f"   Imbalance ratio: {(len(self.y_full) - np.sum(self.y_full == CFG.fraud_label))/max(np.sum(self.y_full == CFG.fraud_label), 1):.1f}:1")
   
        # Add report generator
        self.report_generator = FinalReportGenerator(self.dirs['reports'])
        
        self.debug_mode = True  # Set to True to see all analysis in console

    def _load_summaries(self):
        """Read successful paper configurations for the selected classifiers."""
        summaries = {}
        for path in sorted(self.dirs['stats'].glob('*_summary.json')):
            try:
                with path.open(encoding='utf-8') as handle:
                    summary = json.load(handle)
            except (OSError, json.JSONDecodeError):
                continue
            if (isinstance(summary, dict) and 'error' not in summary
                    and summary.get('pipeline') in self.all_pipelines
                    and summary.get('classifier') in self.all_classifiers
                    and summary.get('successful_runs', 0) > 0):
                key = (summary['pipeline'], summary['classifier'])
                canonical_name = f'{key[0]}_{key[1]}_summary.json'
                if key not in summaries or path.name == canonical_name:
                    summaries[key] = summary
        current_summaries = []
        for (pipeline, classifier), summary in summaries.items():
            if summary.get('std_ddof') != 1:
                # Recompute legacy summaries from saved runs without retraining.
                summary = self.analyzer.calculate_30_run_summary(pipeline, classifier)
                if 'error' in summary:
                    print(f"Skipping {pipeline} + {classifier}: saved runs are required "
                          "to recompute sample standard deviations.")
                    continue
            current_summaries.append(summary)
        return current_summaries
   
    def generate_final_comparison_tables(self, batch_name: str):
        """Generate final comparison tables for thesis."""
        print(f"\n📋 GENERATING FINAL COMPARISON TABLES FOR THESIS")
        
        # Load all summaries
        all_summaries = self._load_summaries()

        if not all_summaries:
            print("❌ No summary data available for tables")
            return
        
        # Generate thesis table
        thesis_table = self.report_generator.generate_thesis_table(all_summaries)
        
        # Save CSV table
        csv_path = self.dirs['reports'] / f"{batch_name}_thesis_comparison_table.csv"
        thesis_table.to_csv(csv_path, index=False)
        print(f"✅ Thesis comparison table saved: {csv_path}")
        
        # Generate LaTeX table
        latex_table = self.report_generator.generate_latex_table(thesis_table.head(10))
        latex_path = self.dirs['reports'] / f"{batch_name}_thesis_table_latex.tex"
        with open(latex_path, 'w') as f:
            f.write(latex_table)
        print(f"✅ LaTeX table saved: {latex_path}")
        
        # Generate executive summary
        executive_summary = self.report_generator.generate_executive_summary(thesis_table)
        summary_path = self.dirs['reports'] / f"{batch_name}_executive_summary.txt"
        with open(summary_path, 'w') as f:
            f.write(executive_summary)
        print(f"✅ Executive summary saved: {summary_path}")
        
        # Print top 5 methods
        print(f"\n🏆 TOP 5 METHODS BY RECALL:")
        print(f"{'='*80}")
        for i, (_, row) in enumerate(thesis_table.head(5).iterrows(), 1):
            print(f"\n{i}. {row['Method']} + {row['Classifier']}")
            print(f"   Recall: {row['Recall']}")
            print(f"   Precision: {row['Precision']}")
            print(f"   F1-Score: {row['F1-Score']}")
            print(f"   Avg FP: {row['Avg_FP']}")
            print(f"   Avg ROI: {row['Avg_ROI']}")
        
        # Also print the table for easy copying
        print(f"\n📊 TABLE FOR THESIS PAPER (copy-paste ready):")
        print(f"{'='*80}")
        print(thesis_table.head(10).to_string(index=False))
        
        return thesis_table
   
    def run_single_experiment(self, pipeline_name: str, classifier_name: str,
                            run_number: int = 1, verbose: bool = True) -> Optional[Dict]:
        """Run one pipeline-classifier experiment and save its results."""
        validate_pipeline_names([pipeline_name])
        import numpy as np
        #import json
        
        # Start timing for this run
        run_start_time = time.time()
        
        # Create console capture for potential saving
        console_buffer = io.StringIO()
        
        try:
            
            # Auto mode:       
            # Use explicit seed list (1-indexed run_number -> 0-indexed list)
            if NUM_REPETITIONS == len(RUN_SEEDS):
                run_seed = RUN_SEEDS[run_number - 1]
            else:
                # fallback if someone increases NUM_REPETITIONS manually
                run_seed = 42 + run_number * 100
          
            print(f"\n🔐 🔐 🔐 RUN {run_number} SEED: {run_seed}")
            print("   (This should be DIFFERENT for each run!)")

            # ⭐⭐⭐⭐ IMPORTANT: Update config module DIRECTLY ⭐⭐⭐⭐
            import config
            config.CFG.random_state = run_seed  # FORCE UPDATE
            # Also call set_all_seeds for other libraries
            set_all_seeds(run_seed)         


            # ⭐⭐⭐⭐ VERIFY the seed was updated ⭐⭐⭐⭐
            print(f"🔍 Verification 1: config.CFG.random_state = {config.CFG.random_state}")
            print(f"🔍 Verification 2: np.random.random() = {np.random.random():.6f}")

            # (optional) capture once
            console_buffer.write(f"🔐 RUN {run_number} SEED: {run_seed}\n")
            
            
            
            
            # ========== Split data with THIS run's seed ==========
            splits = split_and_scale(self.X_full, self.y_full, seed=run_seed)
            
            
            # DEBUG: Check if split is actually different (CRITICAL for XGB issue)
            fraud_in_train = np.sum(splits.y_train == CFG.fraud_label)
            fraud_in_test = np.sum(splits.y_test == CFG.fraud_label)
            print(f"🔍 This run split: Train fraud = {fraud_in_train}, Test fraud = {fraud_in_test}")
            console_buffer.write(f"🔍 This run split: Train fraud = {fraud_in_train}, Test fraud = {fraud_in_test}\n")
            
            # Print to notebook AND capture
            if verbose:
                header = f"\n{'='*80}\n🏃 RUN {run_number}/{NUM_REPETITIONS}: {pipeline_name} + {classifier_name}\n   Seed: {run_seed}\n{'='*80}"
                print(header)  # Show in notebook
                console_buffer.write(header + "\n")  # Capture for file
            
            # Initial statistics
            initial_fraud = np.sum(splits.y_train == CFG.fraud_label)
            initial_total = len(splits.y_train)
            initial_ratio = initial_fraud / initial_total * 100
            
            # Apply the selected pipeline and retain row-origin flags.
            pipeline_func = self.all_pipelines[pipeline_name]
            with collect_cleaning_stats() as cleaning_steps:
                X_aug, y_aug, is_generated = pipeline_func(splits.x_train, splits.y_train)
            
            # ========== CRITICAL FIX 2: VERIFY GAN ACTUALLY WORKED ==========
            print(f"\n🔍 PIPELINE '{pipeline_name}' OUTPUT VERIFICATION:")
            print(f"   - Original samples: {len(splits.x_train):,}")
            print(f"   - Augmented samples: {len(X_aug):,}")
            print(f"   - Samples added: {len(X_aug) - len(splits.x_train):,}")
                                   
            # ========== ENHANCED SAMPLE TRACKING ==========
            print(f"\n📊 SAMPLE ORIGINS:")
            
            # Get original statistics
            original_total = len(splits.y_train)
            original_fraud = int(np.sum(splits.y_train == CFG.fraud_label))
            original_legit = original_total - original_fraud
            
            # Count samples in final dataset by type
            real_count = int(np.sum(is_generated == REAL))
            smote_count = int(np.sum(is_generated == SMOTE_SYN))
            gan_count = int(np.sum(is_generated == GAN_SYN))
            
            # Calculate REAL samples breakdown (fraud vs legit)
            real_indices = np.where(is_generated == REAL)[0] if real_count > 0 else np.array([])
            if real_count > 0:
                real_y = y_aug[real_indices]
                real_fraud = int(np.sum(real_y == CFG.fraud_label))
                real_legit = real_count - real_fraud
            else:
                real_fraud = 0
                real_legit = 0
                        
            
            # ----------------------------
            # REMOVALS (real + synthetic)
            # ----------------------------
            # Sum measured removals across every cleaning step in this run.
            removed_real = sum(step["removed_real"] for step in cleaning_steps)
            removed_real_fraud = sum(step["removed_real_fraud"] for step in cleaning_steps)
            removed_real_legit = sum(step["removed_real_legit"] for step in cleaning_steps)
            removed_smote = sum(step["removed_smote"] for step in cleaning_steps)
            removed_gan = sum(step["removed_gan"] for step in cleaning_steps)
            removed_total = sum(step["removed_total"] for step in cleaning_steps)
            removed_fraud = sum(step["removed_fraud"] for step in cleaning_steps)
            removed_legit = sum(step["removed_legit"] for step in cleaning_steps)

            # Generated samples include both retained and subsequently removed rows.
            smote_generated = int(smote_count + removed_smote)
            gan_generated = int(gan_count + removed_gan)

            
            # Final dataset statistics
            final_total = len(y_aug)
            final_fraud = int(np.sum(y_aug == CFG.fraud_label))
            final_legit = final_total - final_fraud
            
            # Display the original dataset counts.
            print(f"   ORIGINAL DATASET:")
            print(f"   - Total: {original_total:,}")
            print(f"   - Fraud: {original_fraud:,}")
            print(f"   - Legit: {original_legit:,}")
            
            print(f"\n   PIPELINE '{pipeline_name}' RESULTS:")
            print(f"   - SMOTE_SYN (retained): {smote_count:,}")
            print(f"   - GAN_SYN (retained): {gan_count:,}")
            print(f"   - Measured removals (all cleaning steps): {removed_total:,}")
            print(f"     • Removed real:  {removed_real:,} (fraud={removed_real_fraud:,}, legit={removed_real_legit:,})")
            print(f"     • Removed SMOTE: {removed_smote:,}")
            print(f"     • Removed GAN: {removed_gan:,}")
            
            #print(f"   - CLEANED (removed): {cleaned_removed:,}")
            #if cleaned_fraud > 0 or cleaned_legit > 0:
            #    print(f"     • Fraud removed: {cleaned_fraud:,}")
            #    print(f"     • Legit removed: {cleaned_legit:,}")
            
            print(f"\n   AFTER PIPELINE:")
            print(f"   - REAL samples kept: {real_count:,}")
            print(f"     • Fraud: {real_fraud:,}")
            print(f"     • Legit: {real_legit:,}")
            print(f"   - Final total: {final_total:,} = REAL({real_count:,}) + SMOTE({smote_count:,}) + GAN({gan_count:,})")
            print(f"   - Final fraud: {final_fraud:,} ({final_fraud/final_total*100:.2f}%)")
            print(f"   - Final legit: {final_legit:,}")
            
            # Correct accounting including synthetic removals
            calculated_total = original_total + smote_generated + gan_generated - removed_total

            if abs(calculated_total - final_total) <= 1:  # Allow small rounding
                print(f"\n   ✅ VERIFICATION:")
                print(f"   {original_total:,} + {smote_generated:,} + {gan_generated:,} - {removed_total:,} = {calculated_total:,}")
                print(f"   Actual: {final_total:,}")
            else:
                print(f"\n   ⚠  VERIFICATION WARNING:")
                print(f"   Calculated: {calculated_total:,}")
                print(f"   Actual: {final_total:,}")
                print(f"   Difference: {abs(calculated_total - final_total)}")
            
            # Store in sampling_counts (for JSON output)
            sampling_counts = {
                'ORIGINAL_TOTAL': original_total,
                'ORIGINAL_FRAUD': original_fraud,
                'ORIGINAL_LEGIT': original_legit,
                'REAL_KEPT': real_count,
                'REAL_FRAUD_KEPT': real_fraud,
                'REAL_LEGIT_KEPT': real_legit,
                'SMOTE_SYN': smote_count,
                'GAN_SYN': gan_count,
                #'CLEANED_REMOVED': cleaned_removed,
                #'CLEANED_FRAUD': cleaned_fraud,
                #'CLEANED_LEGIT': cleaned_legit,
                
                # Kept
                'SMOTE_KEPT': smote_count,
                'GAN_KEPT': gan_count,
                'REAL_KEPT': real_count,
                
                # Generated (before cleaning)
                'SMOTE_GENERATED': smote_generated,
                'GAN_GENERATED': gan_generated,
                
                # Removed (cleaning)
                'REMOVED_TOTAL': removed_total,
                'REMOVED_FRAUD': removed_fraud,
                'REMOVED_LEGIT': removed_legit,
                'REMOVED_REAL': removed_real,
                'REMOVED_SMOTE': removed_smote,
                'REMOVED_GAN': removed_gan,
                
                # (optional) real-only removed breakdown
                'REMOVED_REAL_FRAUD': removed_real_fraud,
                'REMOVED_REAL_LEGIT': removed_real_legit,

                'FINAL_TOTAL': final_total,
                'FINAL_FRAUD': final_fraud,
                'FINAL_LEGIT': final_legit,
                'TOTAL_ADDED': len(X_aug) - len(splits.x_train),
                'FRAUD_ADDED': final_fraud - original_fraud
            }            
            
            
            # ============================
            # ======================================================================            
            # ========== QUICK TOMEK CHECK ==========
            print(f"\n🔍 QUICK TOMEK CHECK:")
            print(f"   Pipeline name: {pipeline_name}")
            print(f"   Contains 'tomek' in name: {'tomek' in pipeline_name.lower()}")
            
            # Check if Tomek was supposed to run
            if 'tomek' in pipeline_name.lower():
                print(f"   ⚠  Pipeline '{pipeline_name}' should apply Tomek cleaning")               
                print(f"   Measured removals (all cleaning steps): {removed_total:,}")
                if removed_total > 0:
                    print(f"     • Removed real:  {removed_real:,} (fraud={removed_real_fraud:,}, legit={removed_real_legit:,})")
                    print(f"     • Removed SMOTE: {removed_smote:,}")
                    print(f"     • Removed GAN: {removed_gan:,}")
                else:
                    print(f"     ⚠  No samples were removed by cleaning stages!")

            else:
                print(f"   Pipeline doesn't contain 'tomek' - no Tomek expected")
            
            # Check generation separately from retention after cleaning.
            if 'gan' in pipeline_name.lower() and gan_generated == 0:
                print(f"\n⚠  WARNING: Pipeline '{pipeline_name}' claims to use GAN but produced ZERO GAN samples!")
                print(f"   This might indicate:")
                print(f"   1. GAN training failed")
                print(f"   2. GAN timeout (check timeout settings)")
                print(f"   3. Fallback to SMOTE was triggered")
            
            # Calculate final_fraud_pct FIRST
            original_fraud_pct = original_fraud / original_total * 100
            final_fraud_pct = final_fraud / final_total * 100 if final_total > 0 else 0
            augmented_fraud_pct = final_fraud_pct
            
            print(f"\n🔍 FRAUD PERCENTAGES:")
            print(f"   - Original training: {original_fraud_pct:.2f}% ({original_fraud}/{original_total})")
            print(f"   - After augmentation: {augmented_fraud_pct:.2f}% ({final_fraud}/{final_total})")
            print(f"   - Target percentage: {CFG.target_fraud_percentage}%")
            
            if pipeline_name != "baseline" and augmented_fraud_pct < CFG.target_fraud_percentage:
                print(f"⚠  WARNING: Did not reach target fraud percentage!")
                print(f"   Difference: {CFG.target_fraud_percentage - augmented_fraud_pct:.2f}% below target")
                

            # Store a checksum of the test indices.
            import hashlib
            if splits.idx_test is not None:
                test_indices_checksum = hashlib.md5(
                    splits.idx_test[:2000].tobytes()
                ).hexdigest()[:16]
                
                print(f"🔍 Test indices checksum (first 2000): {test_indices_checksum}")
                sampling_counts['test_indices_checksum'] = test_indices_checksum
            else:
                print("⚠  No test indices available (older version of data_prep.py)")
                sampling_counts['test_indices_checksum'] = "NOT_AVAILABLE"
            print(f"\n📊 SAMPLE ORIGINS:")
                
            
            # Train and evaluate
            epoch_tracker = None
            if classifier_name in ['nn', 'cnn1d']:
                epoch_tracker = EpochTracker()

            # Use redirect_stdout ONLY for fit_and_score to avoid double capture issues
            with redirect_stdout(console_buffer):
                result = fit_and_score(
                    X_aug, y_aug,
                    splits.x_test, splits.y_test,
                    clf_name=classifier_name,
                    epoch_tracker=epoch_tracker
                )

            # ✅ OPTIONAL: print-only check (does NOT affect training)
            if classifier_name == "xgb":
                print("\n🔴 XGBOOST SEED CHECK (post-fit, print-only):")
                print(f"   Run {run_number} seed: {run_seed}")
            
                from classifiers import get_classifier
                test_xgb = get_classifier("xgb")
            
                print(f"   config.CFG.random_state: {CFG.random_state}")
                print(f"   config.CFG.random_state: {config.CFG.random_state}")
                print(f"   XGBoost.random_state: {getattr(test_xgb, 'random_state', None)}")
            
                # just store for debugging (no forcing)
                self.last_xgb_check = getattr(test_xgb, "random_state", None)
                print(f"   Stored verification: {self.last_xgb_check}")

            # ✅ OPTIONAL: RF print-only seed check (parity with XGBoost; does NOT affect training)
            if classifier_name == "rf":
                print("\n🌲 RANDOM FOREST SEED CHECK (post-fit, print-only):")
                print(f"   Run {run_number} seed: {run_seed}")

                from classifiers import get_classifier
                test_rf = get_classifier("rf")

                print(f"   config.CFG.random_state: {CFG.random_state}")
                print(f"   RandomForest.random_state: {getattr(test_rf, 'random_state', None)}")
                print(f"   RandomForest.n_estimators: {getattr(test_rf, 'n_estimators', None)}")
                print(f"   RandomForest.class_weight: {getattr(test_rf, 'class_weight', None)}")
            

            # ========== CRITICAL FIX 3: XGBOOST DEBUG - Verify results vary ==========
            if classifier_name == 'xgb':
                print(f"\n🔍 XGBOOST DEBUG FOR RUN {run_number}:")
                print(f"   - Seed used: {run_seed}")
                print(f"   - CFG.random_state: {CFG.random_state}")
                
                # Check predictions + probabilities (robust variability check)
                import hashlib
                import numpy as np
                from sklearn.metrics import confusion_matrix
                
                y_pred = result.get('y_pred', None)
                y_prob = result.get('y_prob', None)  # probabilities (preferred)
                
                if y_pred is not None:
                    # Confusion matrix (keep this - it's useful)
                    cm = confusion_matrix(splits.y_test, y_pred)
                    tn, fp, fn, tp = cm.ravel()
                    print(f"   - Confusion matrix: TP={tp}, FP={fp}, FN={fn}, TN={tn}")
                
                    # Quick sanity: how many predicted frauds?
                    print(f"   - Predicted fraud count (sum y_pred): {int(np.sum(y_pred))}")
                    print(f"   - y_pred distribution: {np.unique(y_pred, return_counts=True)}")
                
                # ✅ Best checksum: probabilities (much more sensitive than 0/1 preds)
                if y_prob is not None:
                    prob_sample = np.asarray(y_prob[:2000], dtype=np.float32)  # take 2000 values
                    prob_checksum = hashlib.md5(prob_sample.tobytes()).hexdigest()[:12]
                    print(f"   - Probabilities MD5 checksum (first 2000): {prob_checksum}")
                    sampling_counts['xgb_prob_checksum'] = prob_checksum
                
                    # Save & compare with previous run (probabilities)
                    run_probs_file = self.dirs['runs'] / f"xgb_probs_{pipeline_name}_run_{run_number}.npy"
                    np.save(run_probs_file, prob_sample)
                
                    prev_probs_file = self.dirs['runs'] / f"xgb_probs_{pipeline_name}_run_{run_number-1}.npy"
                    if prev_probs_file.exists():
                        prev_probs = np.load(prev_probs_file)
                        if np.array_equal(prob_sample, prev_probs):
                            print(f"   ⚠  Probabilities IDENTICAL to previous run (first 2000)")
                        else:
                            max_abs_diff = float(np.max(np.abs(prob_sample - prev_probs)))
                            print(f"      Max |Δprob|: {max_abs_diff:.6e}")
                            print(f"   ✅ Probabilities DIFFERENT from previous run (first 2000)")
                else:
                    # Fallback checksum if probabilities not returned
                    if y_pred is not None:
                        pred_sample = np.asarray(y_pred[:2000], dtype=np.int8)
                        pred_checksum = hashlib.md5(pred_sample.tobytes()).hexdigest()[:12]
                        print(f"   - Predictions MD5 checksum (first 2000): {pred_checksum}")
                        sampling_counts['xgb_pred_checksum'] = pred_checksum
                
                        run_preds_file = self.dirs['runs'] / f"xgb_preds_{pipeline_name}_run_{run_number}.npy"
                        np.save(run_preds_file, pred_sample)
                
                        prev_preds_file = self.dirs['runs'] / f"xgb_preds_{pipeline_name}_run_{run_number-1}.npy"
                        if prev_preds_file.exists():
                            prev_preds = np.load(prev_preds_file)
                            if np.array_equal(pred_sample, prev_preds):
                                print(f"   ⚠  Predictions IDENTICAL to previous run (first 2000)")
                            else:
                                diff_count = int(np.sum(pred_sample != prev_preds))
                                print(f"   ✅ Predictions DIFFERENT from previous run (first 2000)")
                                print(f"      Differences: {diff_count} out of 2000")
                                    
            
            # Extract results
            basic_metrics = result.get('metrics', {})
            y_pred = result.get('y_pred', None)
            y_prob = result.get('y_prob', None)
            
            # Calculate advanced metrics
            if y_pred is not None and y_prob is not None:
                advanced_metrics = self.metrics_calculator.calculate_all_metrics(
                    splits.y_test, y_pred, y_prob
                )
                all_metrics = {**basic_metrics, **advanced_metrics}
            else:
                all_metrics = basic_metrics
                
            # ============================
            # Synthetic quality evaluation (TSTR/TRTR + KS)
            # NOTE: this trains extra models -> slower
            # ============================
            synth_quality = None
            
            uses_synth = (smote_count + gan_count) > 0  # better than name contains "gan"/"smote"
            
            # Run it once per pipeline (recommended) to avoid doubling runtime for every repetition
            if uses_synth and classifier_name == "xgb" and run_number == 1:
                try:
                    synth_quality = synthetic_quality_eval(
                        X_aug=X_aug,
                        y_aug=y_aug,
                        is_generated=is_generated,
                        x_test=splits.x_test,
                        y_test=splits.y_test,
                        fraud_label=CFG.fraud_label,
                        clf_name="xgb",
                        seed=run_seed,
                        max_features=30,
                    )
                    print("✅ Synthetic quality computed (run 1).")
            
                    print("synthetic_quality.counts =", synth_quality.get("counts"))
                    print(json.dumps(synth_quality, indent=2, default=float))
            
                except Exception as e:
                    print(f"⚠ Synthetic quality eval failed: {e}")
                    synth_quality = {"error": str(e)}


            # Prepare result
            experiment_result = {
                'run_number': run_number,
                'seed': run_seed,
                'pipeline': pipeline_name,
                'classifier': classifier_name,
                'success': True,
                'timestamp': datetime.now().isoformat(),
                
                # Data statistics
                'initial_samples': initial_total,
                'initial_fraud': initial_fraud,
                'initial_fraud_pct': initial_ratio,
                
                'augmented_samples': final_total,
                'augmented_fraud': final_fraud,
                'augmented_fraud_pct': augmented_fraud_pct,
                
                # Sampling statistics
                'sample_origins': sampling_counts,
                'cleaning_steps': cleaning_steps,
                
                # NEW: synthetic data quality (TSTR + KS)
                'synthetic_quality': synth_quality,
                
                # Save the REAL threshold analysis data (list)
                'threshold_analysis': all_metrics.get('threshold_analysis', []),  # LIST not dict!
                
                # Save optimal thresholds separately
                'optimal_thresholds': {
                    'optimal_for_f1': all_metrics.get('optimal_thresholds', {}).get('max_f1', {}),
                    'optimal_for_profit': all_metrics.get('optimal_thresholds', {}).get('max_profit', {}),
                    'optimal_for_recall': all_metrics.get('optimal_thresholds', {}).get('max_recall', {}),
                    'default_0.5': all_metrics.get('default_threshold', {})
                },
                
                # Performance metrics
                'metrics': all_metrics,
                
                'operational_metrics': {
                'avg_fp_per_run': all_metrics.get('false_positives', 0),
                'fp_rate': all_metrics.get('false_positive_rate', 0),
                'investigation_load': all_metrics.get('false_positives', 0)  # Number of cases to investigate
                }
            }
            
            # Save individual run (always UTF-8)
            run_file = self.dirs['runs'] / f"{pipeline_name}_{classifier_name}_run_{run_number}.json"
            with open(run_file, 'w', encoding='utf-8') as f:
                json.dump(experiment_result, f, indent=2, default=str)
            
            # Save console output
            console_output = console_buffer.getvalue()
            console_path = self.dirs['console'] / f"{pipeline_name}_{classifier_name}_run_{run_number}.txt"
            with open(console_path, 'w', encoding='utf-8') as f:
                f.write(console_output)
            
            # Print after-run summary
            if verbose:
                self._print_after_run_summary(experiment_result, pipeline_name, classifier_name)
            
            # Record run time
            run_time = time.time() - run_start_time
            self.timer.record_run(run_time)
        
            # Force garbage collection to prevent memory issues
            import gc
            gc.collect()
            
            
            return experiment_result
            
        except Exception as e:
            error_msg = f"\n❌ ERROR in run {run_number}: {str(e)}"
            print(error_msg)  # Show in notebook
            console_buffer.write(error_msg + "\n")  # Capture for file
            
            # Also capture traceback for debugging
            import traceback
            error_trace = traceback.format_exc()
            console_buffer.write(f"Traceback:\n{error_trace}\n")
            print(error_trace)
            
            error_result = {
                'run_number': run_number,
                'pipeline': pipeline_name,
                'classifier': classifier_name,
                'success': False,
                'error': str(e),
                'error_trace': error_trace,
                'timestamp': datetime.now().isoformat()
            }
            
            # Save error JSON with UTF-8
            error_file = self.dirs['runs'] / f"{pipeline_name}_{classifier_name}_run_{run_number}_ERROR.json"
            
            #import json
            
            with open(error_file, 'w', encoding='utf-8') as f:
                json.dump(error_result, f, indent=2, default=str)
            
            # Save console output even on error
            console_output = console_buffer.getvalue()
            console_path = self.dirs['console'] / f"{pipeline_name}_{classifier_name}_run_{run_number}_ERROR.txt"
            with open(console_path, 'w', encoding='utf-8') as f:
                f.write(console_output)
            
            # Force garbage collection
            import gc
            gc.collect()
            
            return None
        
    def _print_after_run_summary(self, result: Dict, pipeline: str, classifier: str):
        """Print detailed summary after each run."""
        print(f"\n📊 AFTER-RUN SUMMARY (Run {result['run_number']}/{NUM_REPETITIONS}):")
        print(f"   Pipeline: {pipeline}")
        print(f"   Classifier: {classifier}")
        print(f"   {'─'*60}")
        
        # Sampling statistics
        print(f"\n📈 SAMPLING STATISTICS:")
        print(f"   • Initial fraud: {result['initial_fraud']:,} ({result['initial_fraud_pct']:.2f}%)")
        print(f"   • Final fraud: {result['augmented_fraud']:,} ({result['augmented_fraud_pct']:.2f}%)")
        
        if 'sample_origins' in result:
            samples = result['sample_origins']
            if samples['SMOTE_SYN'] > 0:
                print(f"   • SMOTE synthetic: {samples['SMOTE_SYN']:,}")
            if samples['GAN_SYN'] > 0:
                print(f"   • GAN synthetic: {samples['GAN_SYN']:,}")
            if samples['TOTAL_ADDED'] > 0:
                print(f"   • Total added: {samples['TOTAL_ADDED']:,}")
        
        # Performance metrics
        print(f"\n🎯 PERFORMANCE METRICS:")
        metrics = result['metrics']
        print(f"   • Recall (Fraud Detection): {metrics.get('Recall', 0):.4f}")
        print(f"   • Precision (Alert Accuracy): {metrics.get('Precision', 0):.4f}")
        print(f"   • F1-Score: {metrics.get('F1', 0):.4f}")
        print(f"   • AUC-PR: {metrics.get('AUC_PR', 0):.4f}")
        print(f"   • MCC: {metrics.get('MCC', 0):.4f}")
        
        print(f"\n💰 BUSINESS IMPACT:")
        print(f"   • Net Profit: ${metrics.get('Net_Profit', 0):,.2f}")
        print(f"   • ROI: {metrics.get('ROI', 0):.1f}%")
        
        print(f"\n🔍 THRESHOLD ANALYSIS:")
        print(f"   Current threshold: {metrics.get('used_threshold', CFG.default_threshold):.2f}")
        
        # Display detailed threshold analysis - SINGLE TABLE VERSION
        print(f"\n🔍 DETAILED THRESHOLD ANALYSIS (Default: {CFG.default_threshold:.2f}):")
        if 'threshold_analysis' in metrics or 'threshold_analysis' in result.get('metrics', {}):
            # Get the threshold analysis data
            threshold_data = metrics.get('threshold_analysis', []) or result.get('metrics', {}).get('threshold_analysis', [])
            
            if threshold_data:
                print(f"   Thresh | Recall | Prec   | F1     | TP  | FP  | TN  | FN  | Profit")
                print(f"   -------+--------+--------+--------+-----+-----+-----+-----+----------")
                
                # Sort threshold analysis by threshold value
                sorted_thresholds = sorted(threshold_data, key=lambda x: x.get('threshold', 0))
                
                for ta in sorted_thresholds:
                    thresh = ta.get('threshold', 0)
                    recall = ta.get('recall', 0)
                    precision = ta.get('precision', 0)
                    f1 = ta.get('f1', 0) if 'f1' in ta else (2 * recall * precision / (recall + precision + 1e-10))
                    tp = ta.get('true_positives', ta.get('TP', 0))
                    fp = ta.get('false_positives', ta.get('FP', 0))
                    tn = ta.get('true_negatives', ta.get('TN', 0))
                    fn = ta.get('false_negatives', ta.get('FN', 0))
                    profit = ta.get('net_profit', 0)
                    
                    # Highlight the default threshold
                    if abs(thresh - CFG.default_threshold) < 0.01:
                        print(f"  →{thresh:>6.2f} | {recall:>6.3f} | {precision:>6.3f} | {f1:>6.3f} | "
                              f"{tp:>3} | {fp:>3} | {tn:>3} | {fn:>3} | ${profit:>8,.0f} ← DEFAULT")
                    else:
                        print(f"   {thresh:>6.2f} | {recall:>6.3f} | {precision:>6.3f} | {f1:>6.3f} | "
                              f"{tp:>3} | {fp:>3} | {tn:>3} | {fn:>3} | ${profit:>8,.0f}")
            else:
                print(f"   ⚠  No threshold analysis data available")
        else:
            print(f"   ⚠  No threshold analysis data found in metrics")
            
        # Show optimal thresholds
        opt_thresholds = metrics.get('optimal_thresholds', {})
        if opt_thresholds:
            print(f"\n🎯 OPTIMAL THRESHOLDS:")
            
            if 'max_f1' in opt_thresholds:
                opt = opt_thresholds['max_f1']
                print(f"   • Max F1: {opt.get('threshold', 0):.2f} (F1={opt.get('f1', 0):.3f})")
            
            if 'max_recall' in opt_thresholds:
                opt = opt_thresholds['max_recall']
                print(f"   • Max Recall: {opt.get('threshold', 0):.2f} (Recall={opt.get('recall', 0):.3f})")
            
            if 'max_profit' in opt_thresholds:
                opt = opt_thresholds['max_profit']
                print(f"   • Max Profit: {opt.get('threshold', 0):.2f} (Profit=${opt.get('net_profit', 0):,.0f})")
        
        print(f"{'─'*60}")    


    def run_30_repetitions(self, pipeline_name: str, classifier_name: str, 
                        verbose: bool = True) -> List[Dict]:
        validate_pipeline_names([pipeline_name])
                        
        # Start timing this technique
        self.timer.start_technique(f"{pipeline_name}_{classifier_name}")
    
        if verbose:
            print(f"\n{'='*80}")
            print(f"🔬 STARTING {NUM_REPETITIONS} REPETITIONS")
            print(f"   Pipeline: {pipeline_name}")
            print(f"   Classifier: {classifier_name}")
            print(f"{'='*80}")
        
        all_results = []
        successful_runs = 0
        
        start_time = time.time()
        
        # Check for existing runs
        existing_runs = []
        for run_num in range(1, NUM_REPETITIONS + 1): #Change Repetition here
            run_file = self.dirs['runs'] / f"{pipeline_name}_{classifier_name}_run_{run_num}.json"
            if run_file.exists():
                try:
                    with open(run_file, 'r') as f:
                        result = json.load(f)
                    if (result.get('success', False)
                            and result.get('pipeline') == pipeline_name
                            and result.get('classifier') == classifier_name):
                        existing_runs.append(run_num)
                        all_results.append(result)
                        successful_runs += 1
                except:
                    pass
        
        if existing_runs and verbose:
            print(f"📂 Found {len(existing_runs)} existing successful runs")
        
        # Run remaining repetitions
        for run_num in range(1, NUM_REPETITIONS + 1): #Change Repetition here
            if run_num in existing_runs:
                continue
            
            if verbose:
                print(f"\n🏃 Run {run_num}/{NUM_REPETITIONS}...")
                
            
            # Before every run- Clear memory after each run to prevent accumulation
            self._force_memory_cleanup()
            time.sleep(0.5)  # Small pause to ensure cleanup
            
            #result = self.run_single_experiment(pipeline_name, classifier_name, run_num, verbose)
            result = self.run_single_experiment(
                pipeline_name,
                classifier_name,
                run_number=run_num,
                verbose=verbose
            )
            #result = self.run_single_experiment(pipeline_name, classifier_name, run_number=run, verbose=True)
            #if res is not None and res.get("success", False):
            #    self.summary_data.append(res)

            
            if result and result['success']:
                all_results.append(result)
                successful_runs += 1
            else:
                if verbose:
                    print(f"⚠  Run {run_num} failed")
            
            # Clear memory
            gc.collect()
            time.sleep(0.1)
        
        
        # Calculate the repeated-run summary.
        summary = None
        if successful_runs >= 1:
            summary = self.analyzer.calculate_30_run_summary(pipeline_name, classifier_name)
            
            if 'error' not in summary:
                self._print_30_run_summary(summary, pipeline_name, classifier_name, verbose)
                
                # Save summary
                summary_file = self.dirs['stats'] / f"{pipeline_name}_{classifier_name}_summary.json"
                with open(summary_file, 'w', encoding='utf-8') as f:
                    json.dump(summary, f, indent=2, default=str)
                
                # Also save as CSV
                summary_df = pd.DataFrame([summary])
                csv_file = self.dirs['stats'] / f"{pipeline_name}_{classifier_name}_summary.csv"
                summary_df.to_csv(csv_file, index=False)
                
                # Add to all summaries
                self.all_summaries.append(summary)
                
                # Store baseline for comparison
                if pipeline_name == 'baseline':
                    self.baseline_performance[classifier_name] = summary
        
        total_time = time.time() - start_time
        if verbose:
            status = '✅' if successful_runs == NUM_REPETITIONS else '⚠'
            print(f"\n{status} Repetition check finished in {total_time/60:.1f} minutes")
            print(f"   Successful: {successful_runs}/{NUM_REPETITIONS} runs")
            print(f"   Reused: {len(existing_runs)}; newly successful: {successful_runs - len(existing_runs)}; failed: {NUM_REPETITIONS - successful_runs}")
        
            # Show detailed timing
        if verbose:
            print(f"\n⏱  DETAILED TIMING ANALYSIS:")
            timer_summary = self.timer.get_summary()
            print(f"   Current session execution: {timer_summary['total_execution_time_hours']:.2f} hours")
            print(f"                   = {timer_summary['total_execution_time_minutes']:.1f} minutes")
            print(f"                   = {timer_summary['total_execution_time_seconds']:.0f} seconds")
            
            # Per run timing
            if timer_summary.get('per_run_summary'):
                run_summary = timer_summary['per_run_summary']
                print(f"\n   🏃 PER RUN STATISTICS:")
                print(f"   • Average: {run_summary['average_time_seconds']:.1f} seconds")
                print(f"   • Min: {run_summary['min_time_seconds']:.1f}s, Max: {run_summary['max_time_seconds']:.1f}s")
                print(f"   • Total runs: {run_summary['total_runs']}")
        
        
        # End timing for this technique
        self.timer.end_technique()
    
        return all_results
    
    #Memory Management Enhancement
    def _force_memory_cleanup(self):
        """Force memory cleanup to prevent accumulation."""
        import gc
        import tensorflow as tf
        
        # Clear TensorFlow/Keras session
        try:
            import tensorflow as tf
            tf.keras.backend.clear_session()
        except:
            pass
        
        # Force garbage collection
        gc.collect()
        
        # Optional: Clear CUDA cache if using GPU
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except:
            pass


    def _print_30_run_summary(self, summary: Dict, pipeline_name: str, 
                            classifier_name: str, verbose: bool = True):
        """Print the repeated-run summary."""
        if not verbose:
            return
        
        print(f"\n{'='*80}")
        print(f"📊 {NUM_REPETITIONS}-RUN SUMMARY: {pipeline_name} + {classifier_name}")
        print(f"{'='*80}")
        
        # ================= PRIMARY METRICS SECTION =================
        print(f"\n🎯 PRIMARY EVALUATION METRICS ({summary['successful_runs']}-run mean ± sample SD):")
        print("   Sample SD uses n - 1; N/A means fewer than two observations.")
        print(f"{'─'*60}")
        
        # 1. Confusion Matrix Components (CRITICAL)
        print(f"🔢 CONFUSION MATRIX COMPONENTS:")
        if 'TP_mean' in summary:
            print(f"   • True Positives (Frauds Caught): {summary.get('TP_mean', 0):.0f} ± {format_statistic(summary.get('TP_std'), 1)}")
        if 'TN_mean' in summary:
            print(f"   • True Negatives (Legit Correct): {summary.get('TN_mean', 0):.0f} ± {format_statistic(summary.get('TN_std'), 1)}")
        if 'FP_mean' in summary:
            print(f"   • False Positives (False Alarms): {summary.get('FP_mean', 0):.0f} ± {format_statistic(summary.get('FP_std'), 1)}")
        if 'FN_mean' in summary:
            print(f"   • False Negatives (Missed Frauds): {summary.get('FN_mean', 0):.0f} ± {format_statistic(summary.get('FN_std'), 1)}")
        
        # 2. Core Performance Metrics (MOST IMPORTANT)
        print(f"\n📊 CORE PERFORMANCE METRICS:")
        print(f"   • Recall (Fraud Detection Rate): {summary.get('Recall_mean', 0):.4f} ± {format_statistic(summary.get('Recall_std'), 4)}")
        print(f"   • Precision (Alert Accuracy): {summary.get('Precision_mean', 0):.4f} ± {format_statistic(summary.get('Precision_std'), 4)}")
        print(f"   • F1-Score (Balance): {summary.get('F1_mean', 0):.4f} ± {format_statistic(summary.get('F1_std'), 4)}")
        
        # 3. Advanced Metrics
        print(f"\n📈 ADVANCED METRICS:")
        print(f"   • AUC-PR: {summary.get('AUC_PR_mean', 0):.4f} ± {format_statistic(summary.get('AUC_PR_std'), 4)}")
        print(f"   • MCC: {summary.get('MCC_mean', 0):.4f} ± {format_statistic(summary.get('MCC_std'), 4)}")
        print(f"   • G-Mean: {summary.get('G_Mean_mean', 0):.4f} ± {format_statistic(summary.get('G_Mean_std'), 4)}")
        print(f"   • Balanced Accuracy: {summary.get('Balanced_Accuracy_mean', 0):.4f} ± {format_statistic(summary.get('Balanced_Accuracy_std'), 4)}")
        
        # ================= CONFIDENCE INTERVALS =================
        print(f"\n📊 95% CONFIDENCE INTERVALS:")
        print(f"{'─'*60}")
        
        if 'Recall_ci_lower' in summary:
            print(f"   • Recall CI: [{summary.get('Recall_ci_lower', 0):.4f}, {summary.get('Recall_ci_upper', 0):.4f}]")
            print(f"     CI Width: {summary.get('Recall_ci_width', 0):.4f}")
        
        if 'Precision_ci_lower' in summary:
            print(f"   • Precision CI: [{summary.get('Precision_ci_lower', 0):.4f}, {summary.get('Precision_ci_upper', 0):.4f}]")
        
        if 'F1_ci_lower' in summary:
            print(f"   • F1-Score CI: [{summary.get('F1_ci_lower', 0):.4f}, {summary.get('F1_ci_upper', 0):.4f}]")
        
        # ================= SAMPLING STATISTICS =================
        print(f"\n📋 SAMPLING STATISTICS:")
        print(f"{'─'*60}")
        
        if 'sampling_TOTAL_ADDED_mean' in summary:
            print(f"   • Total Samples Added: {summary['sampling_TOTAL_ADDED_mean']:.0f} ± {format_statistic(summary.get('sampling_TOTAL_ADDED_std'), 0)}")
        
        if 'sampling_SMOTE_SYN_mean' in summary and summary['sampling_SMOTE_SYN_mean'] > 0:
            print(f"   • SMOTE Synthetic: {summary['sampling_SMOTE_SYN_mean']:.0f} ± {format_statistic(summary.get('sampling_SMOTE_SYN_std'), 0)}")
        
        if 'sampling_GAN_SYN_mean' in summary and summary['sampling_GAN_SYN_mean'] > 0:
            print(f"   • GAN Synthetic: {summary['sampling_GAN_SYN_mean']:.0f} ± {format_statistic(summary.get('sampling_GAN_SYN_std'), 0)}")
        
        if 'sampling_FINAL_FRAUD' in summary:
            final_fraud = summary.get('sampling_FINAL_FRAUD_mean', 0)
            final_total = summary.get('sampling_FINAL_TOTAL_mean', 0)
            if final_total > 0:
                fraud_pct = (final_fraud / final_total) * 100
                print(f"   • Final Fraud %: {fraud_pct:.2f}% ({final_fraud:.0f}/{final_total:.0f})")
        
        # ================= BASELINE COMPARISON =================
        if pipeline_name != 'baseline' and classifier_name in self.baseline_performance:
            baseline = self.baseline_performance[classifier_name]
            improvement = ((summary.get('Recall_mean', 0) - baseline.get('Recall_mean', 0)) / 
                         max(baseline.get('Recall_mean', 0.001), 0.001)) * 100
            
            print(f"\n📈 COMPARISON VS BASELINE (No Augmentation):")
            print(f"{'─'*60}")
            print(f"   • Baseline Recall: {baseline.get('Recall_mean', 0):.4f}")
            print(f"   • Selected method recall: {summary.get('Recall_mean', 0):.4f}")
            print(f"   • Recall Improvement: {improvement:+.1f}%")
            
            if 'F1_mean' in summary and 'F1_mean' in baseline:
                f1_improvement = ((summary.get('F1_mean', 0) - baseline.get('F1_mean', 0)) / 
                                max(baseline.get('F1_mean', 0.001), 0.001)) * 100
                print(f"   • F1-Score Improvement: {f1_improvement:+.1f}%")
        
        # ================= SUCCESS RATE =================
        print(f"\n✅ Success Rate: {summary.get('success_rate', 0):.1f}% ({summary.get('successful_runs', 0)}/{NUM_REPETITIONS} runs)")
        print(f"{'='*80}")
        

    def run_multiple_batches(self, batch_numbers: List[int], verbose: bool = True):
        """Run multiple batches at once."""
        unknown = [number for number in batch_numbers if number not in PIPELINE_BATCHES]
        if not batch_numbers or unknown:
            raise ValueError("Batch numbers must be selected from 1, 2, 3 and 4.")
        batches_config = PIPELINE_BATCHES

        print(f"\n{'='*80}")
        print(f"🚀 RUNNING MULTIPLE BATCHES: {batch_numbers}")
        print(f"{'='*80}")
        
        
        # Start timing for all batches
        self.timer.start_batch(f"batches_{'_'.join(str(x) for x in batch_numbers)}")
    
        all_pipelines = []
        batch_names = []
        
        for batch_num in batch_numbers:
            if batch_num in batches_config:
                name, pipelines = batches_config[batch_num]
                all_pipelines.extend(pipelines)
                batch_names.append(name)
        
        # Remove duplicates
        all_pipelines = list(dict.fromkeys(all_pipelines))
        
        if verbose:
            print(f"\n📋 BATCHES SELECTED: {', '.join(batch_names)}")
            print(f"📊 Total pipelines to run: {len(all_pipelines)}")
            print(f"🎯 Total experiments: {len(all_pipelines) * len(self.all_classifiers)}")
            print(f"🏃 Total runs: {len(all_pipelines) * len(self.all_classifiers) * NUM_REPETITIONS:,}")
            
            print("   Existing successful runs are reused; runtime depends on the selected methods and hardware.")

        # Run all pipelines
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_name = f"batch_{'_'.join(str(x) for x in batch_numbers)}_{timestamp}"
        
        print(f"\n▶  Starting execution...")
        print(f"📁 Output directory: {self.output_dir}")
        
        total_combinations = len(all_pipelines) * len(self.all_classifiers)
        completed = 0
        successful_runs = 0
        
        for pipeline in all_pipelines:
            for classifier in self.all_classifiers:
                if verbose:
                    print(f"\n{'─'*60}")
                    print(f"🔬 {completed+1}/{total_combinations}: {pipeline} + {classifier}")
                    print(f"{'─'*60}")
                
                results = self.run_30_repetitions(pipeline, classifier, verbose)
                successful_runs += len(results)
                completed += 1
        
        # Generate final comprehensive analysis
        print(f"\n📊 Generate final comprehensive analysis...")
        self.generate_final_analysis(batch_name, verbose)        
        # After all experiments are complete, generate comprehensive report
        print(f"\n📊 Generating comprehensive thesis report...")
        self.generate_comprehensive_report(batch_name)
        
        # End timing for this batch
        self.timer.end_batch()
        
        # Print timing summary
        print(f"\n⏱  Printing timing summary...")
        self.timer.print_summary()
        
        # Save timing data to file
        self._save_timing_data(batch_name)
        expected_runs = total_combinations * NUM_REPETITIONS
        print(f"Batch successful runs: {successful_runs}/{expected_runs}")
        return successful_runs == expected_runs
    
    def generate_final_analysis(self, batch_name: str, verbose: bool = True):
        """Generate final comprehensive analysis."""
        if verbose:
            print(f"\n{'='*80}")
            print(f"📊 GENERATING FINAL COMPREHENSIVE ANALYSIS")
            print(f"{'='*80}")
        
        # Load all summaries
        self.all_summaries = self._load_summaries()

        if not self.all_summaries:
            print("❌ No summary data available")
            return
        
        # Convert to DataFrame
        df = pd.DataFrame(self.all_summaries)
        
        # Save all summaries
        all_summaries_path = self.dirs['reports'] / f"{batch_name}_all_summaries.csv"
        df.to_csv(all_summaries_path, index=False)
        
        if verbose:
            print(f"✅ All summaries saved: {all_summaries_path}")
        
        # Create Hybrids Comparison Table
        if hasattr(self.plotter, 'create_hybrids_comparison_table'):
            self.plotter.create_hybrids_comparison_table(df, self.dirs['reports'])
        
        # Identify best and worst methods
        self._identify_best_worst_methods(df, verbose)
        
        # Generate insights for thesis
        self._generate_thesis_insights(df, batch_name, verbose)
        
        # Show comprehensive timing analysis
        if verbose:
            print(f"\n{'='*80}")
            print(f"⏱  COMPREHENSIVE TIMING ANALYSIS")
            print(f"{'='*80}")
            
            timing_summary = self.timer.get_summary()
            
            print(f"\n📊 TOTAL EXECUTION TIME:")
            print(f"   • {timing_summary['total_execution_time_hours']:.2f} hours")
            print(f"   • {timing_summary['total_execution_time_minutes']:.1f} minutes")
            print(f"   • {timing_summary['total_execution_time_seconds']:.0f} seconds")
            
            print(f"\n📈 EFFICIENCY METRICS:")
            if timing_summary.get('per_run_summary'):
                run_summary = timing_summary['per_run_summary']
                total_runs_time = run_summary['total_time_all_runs_seconds']
                overhead = timing_summary['total_execution_time_seconds'] - total_runs_time
                efficiency = (total_runs_time / timing_summary['total_execution_time_seconds']) * 100
                
                print(f"   • Experiment execution time: {total_runs_time/60:.1f} minutes")
                print(f"   • Overhead (setup/analysis): {overhead/60:.1f} minutes")
                print(f"   • Efficiency: {efficiency:.1f}%")
            
            print(f"{'='*80}")
        
        # Generate plots with error handling
        if verbose:
            print(f"\n📈 Generating publication-quality plots...")
        
        try:
            self.plotter.plot_top_performers(df, top_n=min(15, len(df)))
        except Exception as e:
            print(f"⚠  Error generating top performers plot: {e}")
        
        # Generate final report document
        self._create_final_report_document(df, batch_name, verbose)
        
        # Generate final comparison tables
        if verbose:
            print(f"\n📋 Generating final comparison tables...")
        self.generate_final_comparison_tables(batch_name)
    
    def _identify_best_worst_methods(self, df: pd.DataFrame, verbose: bool = True):
        """Identify best and worst performing methods with detailed metrics."""
        if 'Recall_mean' not in df.columns:
            return
        
        # Add composite score for ranking (weighted: 60% recall, 30% F1, 10% precision)
        if all(col in df.columns for col in ['Recall_mean', 'F1_mean', 'Precision_mean']):
            df['composite_score'] = (
                df['Recall_mean'] * 0.6 + 
                df['F1_mean'] * 0.3 + 
                df['Precision_mean'] * 0.1
            )
            sort_column = 'composite_score'
        else:
            sort_column = 'Recall_mean'
        
        # Best methods (top 15 by composite score or recall)
        self.best_methods = df.nlargest(15, sort_column).to_dict('records')
        
        # Worst methods (bottom 15, excluding baseline for fair comparison)
        non_baseline = df[df['pipeline'] != 'baseline']
        if len(non_baseline) >= 15:
            self.worst_methods = non_baseline.nsmallest(15, sort_column).to_dict('records')
        else:
            self.worst_methods = df.nsmallest(15, sort_column).to_dict('records')
        
        if verbose and self.debug_mode:
            self._print_best_worst_analysis()
        
    def _print_best_worst_analysis(self):
        """Print detailed best/worst analysis to console."""
        if not self.best_methods:
            return
        
        print(f"\n{'='*80}")
        print(f"🏆 TOP 15 PERFORMING METHODS (Ranked by Composite Score)")
        print(f"{'='*80}")
        
        headers = ["Rank", "Pipeline", "Classifier", "Recall", "Precision", "F1", "AUC-PR", "MCC", "FP", "FN"]
        print(f"{headers[0]:<5} {headers[1]:<25} {headers[2]:<10} {headers[3]:<8} {headers[4]:<10} {headers[5]:<8} {headers[6]:<8} {headers[7]:<6} {headers[8]:<6} {headers[9]:<6}")
        print(f"{'-'*5} {'-'*25} {'-'*10} {'-'*8} {'-'*10} {'-'*8} {'-'*8} {'-'*6} {'-'*6} {'-'*6}")
        
        for i, method in enumerate(self.best_methods[:15], 1):
            pipeline = method['pipeline'][:24] if len(method['pipeline']) > 24 else method['pipeline']
            classifier = method['classifier'][:9] if len(method['classifier']) > 9 else method['classifier']
            
            print(f"{i:<5} {pipeline:<25} {classifier:<10} "
                f"{method.get('Recall_mean', 0):<8.4f} "
                f"{method.get('Precision_mean', 0):<10.4f} "
                f"{method.get('F1_mean', 0):<8.4f} "
                f"{method.get('AUC_PR_mean', 0):<8.4f} "
                f"{method.get('MCC_mean', 0):<6.3f} "
                f"{method.get('FP_mean', 0) if 'FP_mean' in method else 'N/A':<6} "
                f"{method.get('FN_mean', 0) if 'FN_mean' in method else 'N/A':<6}")
            
            if i == 5:  # Add separator after top 5
                print(f"{'-'*5} {'-'*25} {'-'*10} {'-'*8} {'-'*10} {'-'*8} {'-'*8} {'-'*6} {'-'*6} {'-'*6}")
        
        # Print key statistics
        if len(self.best_methods) >= 5:
            recalls = [method.get('Recall_mean', 0) for method in self.best_methods[:5]]
            best_recall = max(recalls)
            worst_of_top5 = min(recalls)
            recall_range_top5 = best_recall - worst_of_top5
            
            print(f"\n📊 TOP 5 STATISTICS:")
            print(f"   • Highest Recall within Top 5: {best_recall:.4f}")
            print(f"   • Lowest Recall within Top 5: {worst_of_top5:.4f}")
            print(f"   • Range in Top 5: {recall_range_top5:.4f}")
            print(f"   • Average Recall (Top 5): {np.mean([m.get('Recall_mean', 0) for m in self.best_methods[:5]]):.4f}")
            print(f"   • Average F1 (Top 5): {np.mean([m.get('F1_mean', 0) for m in self.best_methods[:5]]):.4f}")
        
        # Print worst methods summary
        if self.worst_methods and len(self.worst_methods) >= 5:
            print(f"\n⚠  BOTTOM 5 METHODS:")
            for i, method in enumerate(self.worst_methods[:5], 1):
                print(f"   {i}. {method['pipeline'][:20]:20s} + {method['classifier']:5s}")
                print(f"      Recall: {method.get('Recall_mean', 0):.4f}, F1: {method.get('F1_mean', 0):.4f}")            
				

    def _generate_thesis_insights(self, df: pd.DataFrame, batch_name: str, verbose: bool = True):
        """Generate insights for thesis paper with detailed console output."""
        insights = {
            'highest_recall': {},
            'highest_recall_per_classifier': {},
            'hybrid_analysis': {},
            'cluster_analysis': {},
            'baseline_comparison': {},
            'statistical_analysis': {},
            'key_findings': []
        }
        
        if df.empty:
            return insights
        
        # ================= HIGHEST-RECALL METHOD =================
        if 'Recall_mean' in df.columns:
            best_idx = df['Recall_mean'].idxmax()
            best = df.loc[best_idx]
            insights['highest_recall'] = {
                'selection_metric': 'Recall_mean',
                'successful_runs': int(best.get('successful_runs', 0)),
                'pipeline': best['pipeline'],
                'classifier': best['classifier'],
                'recall': best['Recall_mean'],
                'recall_std': best['Recall_std'],
                'precision': best.get('Precision_mean', 0),
                'precision_std': best.get('Precision_std', 0),
                'f1': best.get('F1_mean', 0),
                'f1_std': best.get('F1_std', 0),
                'auc_pr': best.get('AUC_PR_mean', 0),
                'mcc': best.get('MCC_mean', 0),
                'tp': best.get('TP_mean', 0) if 'TP_mean' in best else None,
                'fp': best.get('FP_mean', 0) if 'FP_mean' in best else None,
                'fn': best.get('FN_mean', 0) if 'FN_mean' in best else None,
                'tn': best.get('TN_mean', 0) if 'TN_mean' in best else None
            }
        
        # ================= HIGHEST RECALL PER CLASSIFIER =================
        if 'Recall_mean' in df.columns and 'classifier' in df.columns:
            best_per_clf = df.loc[df.groupby('classifier')['Recall_mean'].idxmax()]
            for _, row in best_per_clf.iterrows():
                insights['highest_recall_per_classifier'][row['classifier']] = {
                    'pipeline': row['pipeline'],
                    'recall': row['Recall_mean'],
                    'precision': row.get('Precision_mean', 0),
                    'f1': row.get('F1_mean', 0),
                    'improvement': self._calculate_improvement(row, df)
                }
        
        # ================= HYBRID METHODS ANALYSIS =================
        hybrid_df = df[df['pipeline'].map(lambda name: len(pipeline_components(name)) > 1)]
        hybrid_df = hybrid_df[~hybrid_df['pipeline'].str.contains('cluster')]
        
        if len(hybrid_df) > 0:
            insights['hybrid_analysis'] = {
                'count': len(hybrid_df),
                'avg_recall': hybrid_df['Recall_mean'].mean(),
                'avg_precision': hybrid_df['Precision_mean'].mean(),
                'avg_f1': hybrid_df['F1_mean'].mean(),
                'best_hybrid': hybrid_df.loc[hybrid_df['Recall_mean'].idxmax()].to_dict(),
                'complexity_analysis': self._analyze_hybrid_complexity(hybrid_df)
            }
        
        # ================= CLUSTER METHODS ANALYSIS =================
        cluster_df = df[df['pipeline'].str.contains('cluster')]
        if len(cluster_df) > 0:
            insights['cluster_analysis'] = {
                'count': len(cluster_df),
                'avg_recall': cluster_df['Recall_mean'].mean(),
                'avg_precision': cluster_df['Precision_mean'].mean(),
                'avg_f1': cluster_df['F1_mean'].mean(),
                'effectiveness': self._analyze_cluster_effectiveness(cluster_df, df)
            }
        
        # ================= BASELINE COMPARISON =================
        baseline_df = df[(df['pipeline'] == 'baseline') &
                         (df['classifier'] == insights['highest_recall'].get('classifier'))]
        if not baseline_df.empty and insights['highest_recall']:
            baseline_recall = baseline_df['Recall_mean'].mean()
            baseline_precision = baseline_df['Precision_mean'].mean()
            baseline_f1 = baseline_df['F1_mean'].mean()
            best_recall = insights['highest_recall']['recall']
            best_precision = insights['highest_recall']['precision']
            best_f1 = insights['highest_recall']['f1']
            
            insights['baseline_comparison'] = {
                'baseline_recall': baseline_recall,
                'baseline_precision': baseline_precision,
                'baseline_f1': baseline_f1,
                'best_recall': best_recall,
                'best_precision': best_precision,
                'best_f1': best_f1,
                'recall_improvement_pct': ((best_recall - baseline_recall) / baseline_recall) * 100 if baseline_recall else float('nan'),
                'precision_improvement_pct': ((best_precision - baseline_precision) / baseline_precision) * 100 if baseline_precision else float('nan'),
                'f1_improvement_pct': ((best_f1 - baseline_f1) / baseline_f1) * 100 if baseline_f1 else float('nan')
            }
        
        # ================= STATISTICAL ANALYSIS =================
        if 'Recall_std' in df.columns:
            insights['statistical_analysis'] = {
                'avg_recall_std': float(df['Recall_std'].mean()) if df['Recall_std'].notna().any() else None,
                'avg_precision_std': float(df['Precision_std'].mean()) if df['Precision_std'].notna().any() else None,
                'avg_f1_std': float(df['F1_std'].mean()) if df['F1_std'].notna().any() else None,
                'recall_variability': sample_standard_deviation(df['Recall_std']),
                'precision_variability': sample_standard_deviation(df['Precision_std']),
                'method_count': len(df),
                'total_runs': int(df['successful_runs'].sum())
            }
        
        # Generate key findings
        insights['key_findings'] = self._generate_key_findings_text(insights)
        
        # Print detailed insights to console
        if self.debug_mode and verbose:
            self._print_comprehensive_insights(insights)
        
        # Save insights
        insights_path = self.dirs['reports'] / f"{batch_name}_thesis_insights.json"
        with open(insights_path, 'w') as f:
            json.dump(insights, f, indent=2)
        
        return insights
        

    def _print_comprehensive_insights(self, insights: Dict):
        """Print comprehensive insights to console."""
        print(f"\n{'='*80}")
        print(f"🎓 THESIS RESEARCH INSIGHTS")
        print(f"{'='*80}")
        
        # 1. HIGHEST-RECALL METHOD
        if insights.get('highest_recall'):
            best = insights['highest_recall']
            print(f"\n🏆 HIGHEST-RECALL METHOD:")
            print(f"{'─'*60}")
            print(f"   • Pipeline: {best['pipeline']}")
            print(f"   • Classifier: {best['classifier']}")
            print(f"\n   📊 PERFORMANCE METRICS:")
            print(f"      Recall:       {best['recall']:.4f} ± {format_statistic(best.get('recall_std'), 4)}")
            print(f"      Precision:    {best['precision']:.4f} ± {format_statistic(best.get('precision_std'), 4)}")
            print(f"      F1-Score:     {best['f1']:.4f} ± {format_statistic(best.get('f1_std'), 4)}")
            print(f"      AUC-PR:       {best.get('auc_pr', 0):.4f}")
            print(f"      MCC:          {best.get('mcc', 0):.4f}")
            
            if best.get('tp') is not None:
                print(f"\n   🔢 CONFUSION MATRIX (Average per run):")
                print(f"      TP (Frauds Caught):   {best['tp']:.1f}")
                print(f"      TN (Legit Correct):   {best['tn']:.1f}")
                print(f"      FP (False Alarms):    {best['fp']:.1f}")
                print(f"      FN (Missed Frauds):   {best['fn']:.1f}")
        
        # 2. HIGHEST RECALL PER CLASSIFIER
        if insights.get('highest_recall_per_classifier'):
            print(f"\n🎯 HIGHEST-RECALL METHOD PER CLASSIFIER:")
            print(f"{'─'*60}")
            for clf, data in insights['highest_recall_per_classifier'].items():
                print(f"   • {clf.upper()}: {data['pipeline']}")
                print(f"     Recall: {data['recall']:.4f}, F1: {data['f1']:.4f}")
                if data['improvement'] > 0:
                    print(f"     Improvement over baseline: {data['improvement']:+.1f}%")
        
        # 3. BASELINE COMPARISON
        if insights.get('baseline_comparison'):
            comp = insights['baseline_comparison']
            print(f"\n📈 IMPROVEMENT OVER BASELINE (No Augmentation):")
            print(f"{'─'*60}")
            print(f"   Baseline Performance:")
            print(f"     Recall:    {comp['baseline_recall']:.4f}")
            print(f"     Precision: {comp['baseline_precision']:.4f}")
            print(f"     F1-Score:  {comp['baseline_f1']:.4f}")
            
            print(f"\n   Highest-recall Method Performance:")
            print(f"     Recall:    {comp['best_recall']:.4f} ({comp['recall_improvement_pct']:+.1f}%)")
            print(f"     Precision: {comp['best_precision']:.4f} ({comp['precision_improvement_pct']:+.1f}%)")
            print(f"     F1-Score:  {comp['best_f1']:.4f} ({comp['f1_improvement_pct']:+.1f}%)")
        
        # 4. HYBRID METHODS ANALYSIS
        if insights.get('hybrid_analysis'):
            hybrid = insights['hybrid_analysis']
            print(f"\n🔀 HYBRID METHODS ANALYSIS ({hybrid['count']} methods):")
            print(f"{'─'*60}")
            print(f"   Average Performance:")
            print(f"     Recall:    {hybrid['avg_recall']:.4f}")
            print(f"     Precision: {hybrid['avg_precision']:.4f}")
            print(f"     F1-Score:  {hybrid['avg_f1']:.4f}")
            
            if 'complexity_analysis' in hybrid:
                ca = hybrid['complexity_analysis']
                print(f"\n   Complexity Analysis:")
                print(f"     Avg Techniques: {ca.get('avg_complexity', 0):.1f}")
                print(f"     Correlation with Recall: {format_statistic(ca.get('complexity_recall_correlation'), 3)}")
                print(f"     Interpretation: {ca.get('recall_interpretation', 'N/A')}")
        
        # 5. CLUSTER METHODS ANALYSIS
        if insights.get('cluster_analysis'):
            cluster = insights['cluster_analysis']
            print(f"\n🔍 CLUSTER METHODS ANALYSIS ({cluster['count']} methods):")
            print(f"{'─'*60}")
            print(f"   Average Performance:")
            print(f"     Recall:    {cluster['avg_recall']:.4f}")
            print(f"     Precision: {cluster['avg_precision']:.4f}")
            print(f"     F1-Score:  {cluster['avg_f1']:.4f}")
            
            if 'effectiveness' in cluster:
                eff = cluster['effectiveness']
                print(f"\n   Effectiveness vs Non-Cluster:")
                print(f"     Success Rate: {eff.get('success_rate', 0):.1f}%")
                print(f"     Avg Improvement: {eff.get('avg_improvement', 0):+.1f}%")
                print(f"     Positive Cases: {eff.get('positive_count', 0)}")
                print(f"     Negative Cases: {eff.get('negative_count', 0)}")
        
        # 6. STATISTICAL ANALYSIS
        if insights.get('statistical_analysis'):
            stats = insights['statistical_analysis']
            print(f"\n📊 VARIABILITY ACROSS SUCCESSFUL RUNS:")
            print(f"{'─'*60}")
            print(f"   Based on {stats['total_runs']:,} total experimental runs")
            print(f"   Average Sample Standard Deviations:")
            print(f"     Recall:    {format_statistic(stats['avg_recall_std'], 4)}")
            print(f"     Precision: {format_statistic(stats['avg_precision_std'], 4)}")
            print(f"     F1-Score:  {format_statistic(stats['avg_f1_std'], 4)}")
            print("   Between-method variability (sample SD of method SDs):")
            if stats['recall_variability'] is None and stats['precision_variability'] is None:
                print("     N/A: requires at least two methods with available SDs.")
            else:
                print(f"     Recall:    {format_statistic(stats['recall_variability'])}")
                print(f"     Precision: {format_statistic(stats['precision_variability'])}")
        
        # 7. KEY FINDINGS
        if insights.get('key_findings'):
            print(f"\n🔑 KEY FINDINGS FOR THESIS:")
            print(f"{'─'*60}")
            for i, finding in enumerate(insights['key_findings'], 1):
                print(f"   {i}. {finding}")
        
        print(f"\n{'='*80}")        
    

    def _save_timing_data(self, batch_name: str):
        """Save timing data to file."""
        timing_summary = self.timer.get_summary()
        
        # Save as JSON
        timing_json_path = self.dirs['reports'] / f"{batch_name}_timing_summary.json"
        with open(timing_json_path, 'w') as f:
            json.dump(timing_summary, f, indent=2)
        
        # Save as CSV (flattened for readability)
        timing_csv_data = []
        
        # Total timing
        timing_csv_data.append({
            'category': 'total',
            'name': 'total_execution',
            'time_seconds': timing_summary['total_execution_time_seconds'],
            'time_minutes': timing_summary['total_execution_time_minutes'],
            'time_hours': timing_summary['total_execution_time_hours']
        })
        
        # Per run timing
        if timing_summary.get('per_run_summary'):
            run_summary = timing_summary['per_run_summary']
            timing_csv_data.append({
                'category': 'per_run',
                'name': 'average_per_run',
                'time_seconds': run_summary['average_time_seconds'],
                'time_minutes': run_summary['average_time_seconds'] / 60,
                'count': run_summary['total_runs']
            })
        
        # Per technique timing
        for technique, tech_summary in timing_summary.get('per_technique_summary', {}).items():
            timing_csv_data.append({
                'category': 'per_technique',
                'name': technique,
                'time_seconds': tech_summary['total_time_seconds'],
                'time_minutes': tech_summary['total_time_seconds'] / 60,
                'avg_time_seconds': tech_summary['average_time_seconds'],
                'count': tech_summary['count']
            })
        
        # Per batch timing
        for batch, batch_summary in timing_summary.get('per_batch_summary', {}).items():
            timing_csv_data.append({
                'category': 'per_batch',
                'name': batch,
                'time_seconds': batch_summary['total_time_seconds'],
                'time_minutes': batch_summary['total_time_seconds'] / 60,
                'avg_time_seconds': batch_summary['average_time_seconds'],
                'count': batch_summary['count']
            })
        
        timing_csv_path = self.dirs['reports'] / f"{batch_name}_timing_summary.csv"
        timing_df = pd.DataFrame(timing_csv_data)
        timing_df.to_csv(timing_csv_path, index=False)
        
        print(f"✅ Timing summary saved:")
        print(f"   • JSON: {timing_json_path}")
        print(f"   • CSV: {timing_csv_path}")
        
        return timing_summary


    def _calculate_improvement(self, row: pd.Series, df: pd.DataFrame) -> float:
        """Calculate improvement over baseline with detailed metrics."""
        if row['pipeline'] == 'baseline':
            return 0.0
        
        baseline_row = df[(df['pipeline'] == 'baseline') & 
                         (df['classifier'] == row['classifier'])]
        
        if not baseline_row.empty:
            baseline_recall = baseline_row['Recall_mean'].iloc[0]
            if baseline_recall > 0:
                return ((row['Recall_mean'] - baseline_recall) / baseline_recall) * 100
        return 0.0
        
    def _analyze_hybrid_complexity(self, hybrid_df: pd.DataFrame) -> Dict:
        """Analyze hybrid method complexity vs performance."""
        complexity_scores = []
        recalls = []
        precisions = []
        f1_scores = []
        
        for _, row in hybrid_df.iterrows():
            pipeline = row['pipeline']
            # Count number of techniques in hybrid
            complexity = len(pipeline_components(pipeline)) + int(pipeline.startswith('cluster_'))
            complexity_scores.append(complexity)
            recalls.append(row['Recall_mean'])
            precisions.append(row.get('Precision_mean', 0))
            f1_scores.append(row.get('F1_mean', 0))
        
        def correlation_with_complexity(values):
            values = np.asarray(values, dtype=float)
            if (len(values) < 2 or not np.all(np.isfinite(values))
                    or len(set(complexity_scores)) < 2 or len(set(values)) < 2):
                return None
            return float(np.corrcoef(complexity_scores, values)[0, 1])

        result = {}
        if complexity_scores and recalls:
            # Calculate correlations
            recall_corr = correlation_with_complexity(recalls)
            precision_corr = correlation_with_complexity(precisions)
            f1_corr = correlation_with_complexity(f1_scores)
            
            result = {
                'avg_complexity': np.mean(complexity_scores),
                'std_complexity': np.std(complexity_scores),
                'complexity_recall_correlation': recall_corr,
                'complexity_precision_correlation': precision_corr,
                'complexity_f1_correlation': f1_corr,
                'recall_interpretation': self._interpret_correlation(recall_corr),
                'precision_interpretation': self._interpret_correlation(precision_corr),
                'f1_interpretation': self._interpret_correlation(f1_corr)
            }
        
        return result
    
    
    def _analyze_cluster_effectiveness(self, cluster_df: pd.DataFrame, all_df: pd.DataFrame) -> Dict:
        """Analyze cluster method effectiveness with detailed metrics."""
        improvements = []
        recall_improvements = []
        precision_improvements = []
        f1_improvements = []
        
        for _, cluster_row in cluster_df.iterrows():
            pipeline_name = cluster_row['pipeline']
            classifier = cluster_row['classifier']
            
            # Find non-cluster version
            non_cluster_name = pipeline_name.removeprefix('cluster_')
            non_cluster_row = all_df[(all_df['pipeline'] == non_cluster_name) & 
                                   (all_df['classifier'] == classifier)]
            
            if not non_cluster_row.empty:
                # Calculate improvements
                recall_imp = ((cluster_row['Recall_mean'] - 
                             non_cluster_row['Recall_mean'].iloc[0]) / 
                            non_cluster_row['Recall_mean'].iloc[0]) * 100
                
                precision_imp = ((cluster_row.get('Precision_mean', 0) - 
                                non_cluster_row['Precision_mean'].iloc[0]) / 
                               non_cluster_row['Precision_mean'].iloc[0]) * 100
                
                f1_imp = ((cluster_row.get('F1_mean', 0) - 
                          non_cluster_row['F1_mean'].iloc[0]) / 
                         non_cluster_row['F1_mean'].iloc[0]) * 100
                
                improvements.append(recall_imp)
                recall_improvements.append(recall_imp)
                precision_improvements.append(precision_imp)
                f1_improvements.append(f1_imp)
        
        if improvements:
            return {
                'avg_improvement': np.mean(improvements),
                'median_improvement': np.median(improvements),
                'std_improvement': np.std(improvements),
                'avg_recall_improvement': np.mean(recall_improvements),
                'avg_precision_improvement': np.mean(precision_improvements),
                'avg_f1_improvement': np.mean(f1_improvements),
                'positive_count': sum(1 for x in improvements if x > 0),
                'negative_count': sum(1 for x in improvements if x < 0),
                'neutral_count': sum(1 for x in improvements if x == 0),
                'success_rate': (sum(1 for x in improvements if x > 0) / len(improvements)) * 100
            }
        return {}
        
    def _interpret_correlation(self, correlation: Optional[float]) -> str:
        """Interpret correlation coefficient with numerical values."""
        if correlation is None or not np.isfinite(correlation):
            return ("Not available: requires at least two methods with finite metrics "
                    "and variation in both technique count and the metric.")
        abs_corr = abs(correlation)
        if abs_corr < 0.1:
            return f"Near-zero linear association (r = {correlation:.3f})"
        elif abs_corr < 0.3:
            return f"Weak relationship (r = {correlation:.3f})"
        elif abs_corr < 0.5:
            return f"Moderate relationship (r = {correlation:.3f})"
        elif abs_corr < 0.7:
            return f"Strong relationship (r = {correlation:.3f})"
        else:
            return f"Very strong relationship (r = {correlation:.3f})"
            
    def _generate_key_findings_text(self, insights: Dict) -> List[str]:
        """Generate key findings for thesis paper with performance metrics."""
        findings = []
        
        # Best overall method
        if insights['highest_recall']:
            best = insights['highest_recall']
            findings.append(
                f"Highest-recall method: {best['pipeline']} with {best['classifier']} classifier "
                f"achieved {best['recall']:.4f} recall, {best['precision']:.4f} precision, and "
                f"{best['f1']:.4f} F1-score across {best['successful_runs']} successful runs."
            )
        
        # Baseline comparison
        if insights['baseline_comparison']:
            comp = insights['baseline_comparison']
            findings.append(
                f"Compared with the same classifier's baseline, the highest-recall method changes recall "
                f"by {comp['recall_improvement_pct']:+.1f}%, precision by {comp['precision_improvement_pct']:+.1f}%, "
                f"and F1-score by {comp['f1_improvement_pct']:+.1f}%."
            )
        
        # Hybrid methods
        if insights['hybrid_analysis']:
            hybrid = insights['hybrid_analysis']
            findings.append(
                f"Hybrid sampling methods (n={hybrid['count']}) achieved average recall of "
                f"{hybrid['avg_recall']:.4f}, precision of {hybrid['avg_precision']:.4f}, and "
                f"F1-score of {hybrid['avg_f1']:.4f}."
            )
            
            if 'complexity_analysis' in hybrid:
                comp = hybrid['complexity_analysis']
                correlation = comp.get('complexity_recall_correlation')
                if correlation is not None and abs(correlation) > 0.1:
                    findings.append(
                        f"Hybrid complexity shows {comp['recall_interpretation'].lower()} with recall "
                        f"(r = {comp.get('complexity_recall_correlation', 0):.3f}), indicating that "
                        f"adding more techniques does not guarantee better performance."
                    )
        
        # Cluster methods
        if insights['cluster_analysis']:
            cluster = insights['cluster_analysis']
            findings.append(
                f"Cluster-based methods (n={cluster['count']}) achieved average recall of "
                f"{cluster['avg_recall']:.4f}, precision of {cluster['avg_precision']:.4f}, "
                f"and F1-score of {cluster['avg_f1']:.4f}."
            )
            if 'effectiveness' in cluster:
                eff = cluster.get('effectiveness') or {}
            
                success_rate = eff.get('success_rate', 0)
                avg_recall_improvement = eff.get('avg_recall_improvement', 0)
            
                if success_rate > 50:
                    findings.append(
                        f"Cluster methods improved performance in {success_rate:.1f}% of cases "
                        f"compared to non-cluster versions, with average recall improvement of "
                        f"{avg_recall_improvement:+.1f}%."
                    )
                else:
                    findings.append(
                        f"Cluster methods showed limited improvement, effective in only "
                        f"{success_rate:.1f}% of cases compared to non-cluster versions."
                    )
                    
        # Repeated-run summary
        findings.append(
            f"Experiments were configured for {NUM_REPETITIONS} repetitions per method. "
            "See the statistical summaries for successful run counts and uncertainty estimates."
        )
        
        # Business impact
        if insights.get('highest_recall') and insights['highest_recall'].get('fp') is not None:
            best = insights['highest_recall']
            findings.append(
                f"Operational impact: Highest-recall method averages {best['tp']:.1f} frauds caught, "
                f"{best['fp']:.1f} false alarms, and {best['fn']:.1f} missed frauds per run."
            )
        
        return findings

    
    
    def _create_final_report_document(self, df: pd.DataFrame, batch_name: str, verbose: bool = True):
        """Write a descriptive report from the current, filtered summaries."""
        if df.empty:
            return None
        thesis_table = self.report_generator.generate_thesis_table(df.to_dict('records'))
        lines = [
            f"EXPERIMENT REPORT - {batch_name}",
            f"Generated: {datetime.now().isoformat()}",
            f"Dataset: {CFG.dataset_label} ({CFG.dataset})",
            f"Pipeline-classifier combinations: {len(df)}",
            f"Configured repetitions per combination: {NUM_REPETITIONS}",
            f"Successful runs represented: {int(df['successful_runs'].sum())}",
            "Reported SDs use the sample standard deviation (n - 1).",
            "N/A denotes an unavailable statistic, including SD with fewer than two observations.",
            f"Target training fraud percentage: {CFG.target_fraud_percentage:g}%",
            "Baseline retains the original training distribution.",
            "",
            "HIGHEST OBSERVED MEAN BY METRIC",
        ]
        for metric in ('Recall', 'Precision', 'F1', 'AUC_PR', 'MCC'):
            column = metric + '_mean'
            if column not in df or not df[column].notna().any():
                continue
            maximum = df[column].max()
            tied = df.loc[df[column] == maximum]
            names = ', '.join(f"{row['pipeline']} + {row['classifier']}" for _, row in tied.iterrows())
            lines.append(f"{metric}: {names} ({maximum:.4f})")
        lines += [
            "", "TOP THREE BY RECALL", thesis_table.head(3).to_string(index=False),
            "", "INTERPRETATION",
            "These are descriptive test-set comparisons; different metrics can favor different methods.",
            "Threshold-grid maxima are exploratory test-set results, not validation-selected thresholds.",
            "Profit and ROI use the configured cost assumptions.",
            "", f"Reports: {self.dirs['reports']}", f"Plots: {self.dirs['plots']}",
        ]
        report_content = "\n".join(lines) + "\n"
        report_path = self.dirs['reports'] / f"{batch_name}_FINAL_REPORT.txt"
        report_path.write_text(report_content, encoding='utf-8')
        if verbose:
            print(f"✅ Final report document saved: {report_path}")
        return report_content


    def generate_comprehensive_report(self, batch_name: str):
        """Generate comprehensive thesis report with all analyses."""
        print(f"\n📊 GENERATING COMPREHENSIVE THESIS REPORT")
        
        # 1. Load all summaries
        all_summaries = self._load_summaries()

        if not all_summaries:
            print("❌ No summary data available")
            return
        
        # 2. Generate comparison table
        report_gen = FinalReportGenerator(self.dirs['reports'])
        thesis_table = report_gen.generate_thesis_table(all_summaries)
        
        # Save table
        table_path = self.dirs['reports'] / f"{batch_name}_thesis_table.csv"
        thesis_table.to_csv(table_path, index=False)
        print(f"✅ Thesis table saved: {table_path}")
        
        # 3. Generate LaTeX table
        latex_table = report_gen.generate_latex_table(thesis_table.head(10))
        latex_path = self.dirs['reports'] / f"{batch_name}_latex_table.tex"
        with open(latex_path, 'w') as f:
            f.write(latex_table)
        print(f"✅ LaTeX table saved: {latex_path}")
        
        # 4. Generate executive summary
        summary_text = report_gen.generate_executive_summary(thesis_table)
        summary_path = self.dirs['reports'] / f"{batch_name}_executive_summary.txt"
        with open(summary_path, 'w') as f:
            f.write(summary_text)
        print(f"✅ Executive summary saved: {summary_path}")
        
        # 5. Try to generate threshold analysis plot
        try:
            # Load threshold data from first successful run
            run_files = [self.dirs['runs'] / f"{summary['pipeline']}_{summary['classifier']}_run_1.json"
                         for summary in all_summaries]
            run_files = [path for path in run_files if path.exists()]
            if run_files:
                with open(run_files[0], 'r') as f:
                    run_data = json.load(f)
                    
                    # Try multiple locations for threshold data
                    threshold_data = None
                    
                    if 'metrics' in run_data and 'threshold_analysis' in run_data['metrics']:
                        threshold_data = run_data['metrics']['threshold_analysis']
                    elif 'threshold_analysis' in run_data:
                        if isinstance(run_data['threshold_analysis'], list):
                            threshold_data = run_data['threshold_analysis']
                    
                    # Plot if we have data
                    if threshold_data and len(threshold_data) > 0:
                        self.plotter.plot_threshold_analysis({
                            'threshold_analysis': threshold_data
                        })
        except Exception as e:
            print(f"⚠  Could not generate threshold plot: {e}")
        
        # 6. Create final report document using the new method
        df = pd.DataFrame(all_summaries)
        self._create_final_report_document(df, batch_name, verbose=True)
        
        print(f"\n✅ COMPREHENSIVE THESIS REPORT GENERATED:")
        print(f"   • Comparison table: {table_path}")
        print(f"   • LaTeX table: {latex_path}")
        print(f"   • Executive summary: {summary_path}")
        
        # Print key findings
        print(f"\n🔑 KEY FINDINGS FOR THESIS PAPER:")
        if not thesis_table.empty:
            print(f"   1. Highest-recall method: {thesis_table.iloc[0]['Method']} with {thesis_table.iloc[0]['Classifier']}")
            print(f"   2. Achieved recall: {thesis_table.iloc[0]['Recall']}")
            print(f"   3. Operational cost: {thesis_table.iloc[0]['Avg_FP']} false alarms per run")
            print(f"   4. Business ROI: {thesis_table.iloc[0]['Avg_ROI']}")


# ============================================
# 🚀 ENTRY POINT
# ============================================

def main(argv=None):
    """Run the menu or command line; cancellation returns before creating a runner."""
    global CLASSIFIER_CHOICE

    overall_start_time = time.time()

    print("\n" + "=" * 80)
    print(f"\U0001F393 THESIS EXPERIMENT: {NUM_REPETITIONS}-REPETITION ANALYSIS")
    print("=" * 80)

    parser = argparse.ArgumentParser(description="Run the 35 paper configurations.")
    parser.add_argument('--dataset', choices=['ulb', 'baf'], default='ulb')
    parser.add_argument('--data-path', type=Path, help='Path to creditcard.csv or Base.csv')
    parser.add_argument('--classifier', choices=['xgb', 'rf', 'nn', 'all'], default='xgb')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--batch', type=int, choices=range(1, 5))
    selection.add_argument('--pipelines', nargs='+', choices=[*VAR_FUNCS, 'all'])
    parser.add_argument('--output-name', default='paper', help='Output folder suffix; reuse only with identical settings')
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        try:
            setup = interactive_setup()
        except (EOFError, KeyboardInterrupt):
            setup = None
        if setup is None:
            print("\nExecution cancelled. No experiments started.")
            return 0
        batch_choice, output_suffix, custom_pipelines = setup
    else:
        args = parser.parse_args(argv)
        CFG.dataset = args.dataset
        CFG.dataset_label = 'creditcard' if args.dataset == 'ulb' else 'baf'
        if args.data_path:
            if args.dataset == 'ulb':
                CFG.data_path = str(args.data_path)
            else:
                CFG.baf_data_path = str(args.data_path)
        CLASSIFIER_CHOICE = args.classifier
        batch_choice = args.batch or 5
        output_suffix = args.output_name
        requested = args.pipelines or ['all']
        if 'all' in requested and len(requested) != 1:
            parser.error("Use 'all' by itself or list individual pipeline names.")
        custom_pipelines = list(VAR_FUNCS) if requested == ['all'] else list(dict.fromkeys(requested))
        validate_pipeline_names(custom_pipelines)

    # Build the runner (its folder prefix now uses CFG.dataset_label)
    runner = Enhanced30RepRunner(output_suffix)
    print(f"\U0001F9E0 Active classifier(s): {runner.all_classifiers}")

    if batch_choice == 5:
        # CUSTOM batch — run the chosen pipelines (or all) for the single model
        total = len(custom_pipelines) * len(runner.all_classifiers)
        done = 0
        successful_runs = 0
        for pl in custom_pipelines:
            for clf in runner.all_classifiers:
                print(f"\n{'-'*60}\n\U0001F52C {done+1}/{total}: {pl} + {clf}\n{'-'*60}")
                results = runner.run_30_repetitions(pl, clf, verbose=True)
                successful_runs += len(results)
                done += 1
        runner.generate_final_analysis(output_suffix, verbose=True)
        runner.generate_comprehensive_report(output_suffix)
        completed_successfully = successful_runs == total * NUM_REPETITIONS
        print(f"Batch successful runs: {successful_runs}/{total * NUM_REPETITIONS}")
    else:
        # NUMBERED batch (1-4) — delegate to the existing multi-batch runner
        completed_successfully = runner.run_multiple_batches([batch_choice], verbose=True)

    overall_total_time = time.time() - overall_start_time
    print(f"\n{'='*80}")
    print(f"\u23F1  TOTAL SCRIPT EXECUTION TIME: {overall_total_time/60:.1f} minutes")
    print(f"\U0001F4C1 Results in: {runner.output_dir}")
    print(f"{'='*80}")
    return 0 if completed_successfully else 1


if __name__ == "__main__":
    exit_code = main()
    if exit_code:
        raise SystemExit(exit_code)
