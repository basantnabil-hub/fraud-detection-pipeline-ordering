"""Configuration for datasets, sampling, classifiers, and experiment outputs."""

from dataclasses import dataclass, field
from typing import Optional, List
import os
import warnings

@dataclass
class Config:
    """Dataset, resampling, model, and runtime settings."""
    
    # ========== DATA & SPLITTING ==========
    data_path: str = field(default="/content/creditcard.csv") #field(default="/content/realspambase.data")
    output_dir: str = field(default="/content/drive/MyDrive/Colab Notebooks/ccfraud_outputs")
    fraud_label: int = field(default=1) # Label for fraud class (usually 1)
    fraud_amount: int = field(default=500)      # Average fraud transaction amount ($)
    investigation_cost: int = field(default=50) # Cost to investigate a false alarm ($)
    target_fraud_percentage: float = field(default=10.0)  # Target fraud percentage after augmentation. 
    smote_fraud_percentage: float = field(default=4.0)  
    gan_fraud_percentage: float = field(default=6.0) 
    smote_UNION_fraud_percentage: float = field(default=5.0)  
    gan_UNION_fraud_percentage: float = field(default=5.0) 
    test_size: float = field(default=0.2)   # Percentage of data for testing
    val_size: float = field(default=0.125)    # Percentage of training data for validation ->  # This gives 10% of total after 20% test split
    scale_features: bool = field(default=True)  # Whether to scale features (StandardScaler)
    random_state: int = field(default=42)   # Random seed for reproducibility

    # ========== DATASET SELECTION (ULB / BAF) ==========
    dataset: str = field(default="ulb")          # "ulb" (frozen) or "baf"
    dataset_label: str = field(default="creditcard")  # folder-name prefix used by run.py

    # ----- BAF (Bank Account Fraud, NeurIPS 2022) -----
    baf_data_path: str = field(default="/content/Base.csv")
    baf_subsample_n: Optional[int] = field(default=250_000)   # None = full 1M (NOT advised on T4)
    baf_target: str = field(default="fraud_bool")
    baf_nominal_cols: List[str] = field(default_factory=lambda: [
        "payment_type", "employment_status", "housing_status", "source", "device_os"])
    baf_sentinel_count_cols: List[str] = field(default_factory=lambda: [
        "prev_address_months_count", "current_address_months_count",
        "bank_months_count", "device_distinct_emails_8w"])
    baf_missing_indicator_cols: List[str] = field(default_factory=lambda: [
        "prev_address_months_count"])             # ~66% missing -> flag, don't silently impute
    baf_drop_cols: List[str] = field(default_factory=lambda: [
        "device_fraud_count", "month"])           # constant / temporal index

    # ========== SAMPLING ==========
    smote_k: int = field(default=5)  # Number of nearest neighbors for SMOTE
    
    # ========== CTGAN ==========
    ctgan_epochs: int = field(default=100) # Number of training epochs for CTGAN
    ctgan_batch_size: int = field(default=256) # Batch size for CTGAN training
    ctgan_generator_lr: float = field(default=1e-4)     # Generator learning rate.
    ctgan_discriminator_lr: float = field(default=1e-4) # Discriminator learning rate.
    
    # ==============================
    # Option B: Guided GAN backend
    # ==============================
    # Choose GAN backend:
    # - "smotified" = Option B (real-only discriminator, guided pool for generator)
    # - "ctgan"     = legacy
    # lets pipelines select Option B without touching other code.
    gan_backend = "smotified"
    
    # Caching behavior (optional but recommended)
    # Control model reuse and cache size.
    gan_cache_enabled = True
    gan_cache_include_guidance_hash = True   # cache differs if guidance pool differs
    gan_cache_max_models = 8                 # avoid unbounded RAM growth
    
    # Guided GAN (SMOTifiedGANMinority) hyperparams (used by gan_wrappers.py)
    # fields are actually referenced by the guided GAN wrapper
    guided_gan_epochs = 100 #200
    guided_gan_batch_size = 256
    guided_gan_lr = 2e-4
    guided_gan_noise_dim = 64
    guided_gan_hidden_dim = 128
    


    # 3. GAN LEARNING RATES (Adjust slightly)    
    # ========== CLUSTERING ==========
    kmeans_k: int = field(default=5)    # Number of clusters for KMeans
   
    
    # ========== PREDICTION THRESHOLD ==========
    default_threshold: float = field(default=0.35)  # Changed from 0.5 to 0.35
    
    # Random Forest
    rf_n_estimators: int = field(default=300)  # Number of trees in random forest
    rf_max_depth: Optional[int] = field(default=None) # Maximum depth of trees (None = unlimited)
    rf_n_jobs: int = field(default=-1) # Use all CPU cores
    rf_class_weight: Optional[str] = field(default="balanced_subsample") # Handle class imbalance
 
    # Decision Tree
    dt_max_depth: Optional[int] = field(default=None)  # Maximum depth of decision tree
    dt_min_samples_leaf: int = field(default=1)        # Minimum samples in leaf nodes
    dt_class_weight: Optional[str] = field(default="balanced") # Handle class imbalance
       
    
    # XGBoost
    xgb_n_estimators: int = field(default=400)  # Number of boosting rounds
    xgb_max_depth: int = field(default=6)   # Maximum tree depth
    xgb_learning_rate: float = field(default=0.05)  # Learning rate (eta)
    xgb_subsample: float = field(default=0.9)   # Subsample ratio of training instances
    xgb_colsample_bytree: float = field(default=0.9)    # Subsample ratio of columns
    xgb_reg_lambda: float = field(default=1.0)  # L2 regularization term
    xgb_n_jobs: int = field(default=-1) # Use all CPU cores
    xgb_scale_pos_weight: Optional[float] = field(default=None) # Control balance of positive/negative weights
    xgb_tree_method = 'hist'      # Tree construction algorithm
    
    # ============================================
    # 🧠 NEURAL NETWORK CONFIGURATION
    # ============================================
    
    # CNN1D Configuration
    cnn_epochs: int = field(default=25)   # Number of epochs for CNN1D training
    cnn_batch: int = field(default=256)   # Batch size for CNN1D
    cnn_patience: int = field(default=5)  # Early stopping patience for CNN1D
    # Neural Network Configuration  
    nn_epochs: int = field(default=100)      # Number of epochs for NN training
    nn_batch_size: int = field(default=128)  # Batch size for NN
    nn_learning_rate: float = field(default=1e-4)  # Learning rate for the feed-forward network.
    nn_validation_split: float = field(default=0.1)  # 10% of training for validation
    
    
    # ========== PERFORMANCE ==========
    max_samples: Optional[int] = field(default=None)
    enable_gan: bool = field(default=True)
    
    # ========== PARALLEL PROCESSING ==========
    n_jobs_parallel: int = field(default=2)
    disable_parallel_warnings: bool = field(default=True)
    
    
    ###################################################################################
    ###################################################################################

    
    def __post_init__(self):
        """Initialize and validate configuration"""
        self._validate_config()
        self._setup_parallel_processing()
    
    def _validate_config(self):
        """Basic validation"""
        if not 0 < self.test_size < 1:
            raise ValueError(f"test_size must be between 0 and 1, got {self.test_size}")
        if not 0 < self.val_size < 1:
            raise ValueError(f"val_size must be between 0 and 1, got {self.val_size}")
        if self.smote_k < 2:
            warnings.warn(f"smote_k should be >= 2, got {self.smote_k}")
    
    def _setup_parallel_processing(self):
        """Configure parallel processing to avoid warnings"""
        os.environ['LOKY_MAX_CPU_COUNT'] = str(self.n_jobs_parallel)
        os.environ['OMP_NUM_THREADS'] = '1'
        os.environ['MKL_NUM_THREADS'] = '1'
        if self.disable_parallel_warnings:
            os.environ['SKLEARN_ASSUME_FINITE'] = '1'


# Global configuration instance
CFG = Config()

def print_config_summary(config: Config):
    """Print a summary of the configuration"""
    print("=" * 60)
    print("CONFIGURATION SUMMARY")
    print("=" * 60)
    
    summary_sections = {
        "Paths": ["data_path", "output_dir"],
        "Data Splitting": ["test_size", "val_size", "random_state"],
        "Sampling": ["smote_k", "enable_gan"],
        "Key Classifiers": ["rf_n_estimators", "xgb_n_estimators", "cnn_epochs"],
        "Performance": ["n_jobs_parallel", "max_samples"]
    }
    
    for section, keys in summary_sections.items():
        print(f"\n📋 {section}:")
        for key in keys:
            if hasattr(config, key):
                value = getattr(config, key)
                print(f"   • {key}: {value}")
    
    print("=" * 60)

# Test if run directly
if __name__ == "__main__":
    print_config_summary(CFG)
    print("\n✅ Configuration is ready!")
    print(f"📁 Output directory: {CFG.output_dir}")
    print(f"📊 Dataset path: {CFG.data_path}")
