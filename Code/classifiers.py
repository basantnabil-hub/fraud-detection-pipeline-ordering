"""Classifier factories for logistic regression, decision trees, random forests, XGBoost, FNN, and 1D-CNN."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from tensorflow import keras
from config import CFG


# Feed-forward neural network classifier.
def get_nn_classifier():
    """Build the feed-forward neural network used in the experiments."""
    class NN:
        def __init__(self, n_features):
            self.n_features = n_features
            self.model = self._build_model()
            self.history = None  # This will store the training history
            
        def _build_model(self):
            model = keras.Sequential([
                keras.layers.Dense(256, activation='relu', 
                                 input_shape=(self.n_features,)),
                keras.layers.Dense(128, activation='relu'),
                keras.layers.Dense(1, activation='sigmoid')
            ])
            
            model.compile(
                # Read the learning rate from the experiment configuration.
                optimizer=keras.optimizers.Adam(
                    learning_rate=float(getattr(CFG, "nn_learning_rate", 1e-4))
                ),
                loss='binary_crossentropy', 
                metrics=['accuracy']
            )
            return model
            
        def fit(self, X, y, validation_split=0.1, epochs=100, batch_size=128, verbose=0, **kwargs):
            # Handle validation_split properly
            if validation_split > 0:
                # Shuffle before splitting because generated samples are
                # appended to the end of the training array.
                X = np.asarray(X); y = np.asarray(y)
                rng = np.random.RandomState(int(getattr(CFG, "random_state", 42)))
                perm = rng.permutation(len(X))
                X, y = X[perm], y[perm]

                # Split data for validation
                split_idx = int(len(X) * (1 - validation_split))
                X_train, X_val = X[:split_idx], X[split_idx:]
                y_train, y_val = y[:split_idx], y[split_idx:]
                
                history_obj = self.model.fit(
                    X_train, y_train,
                    epochs=epochs,
                    batch_size=batch_size,
                    validation_data=(X_val, y_val),
                    verbose=verbose,
                    **kwargs
                )
            else:
                history_obj = self.model.fit(
                    X, y,
                    epochs=epochs,
                    batch_size=batch_size,
                    verbose=verbose,
                    **kwargs
                )
            
            # Store the history dictionary, not the History object
            self.history = history_obj.history
            return self.history
            
        def predict_proba(self, X):
            proba = self.model.predict(X, verbose=0)
            # Return in sklearn format: [prob_class0, prob_class1]
            return np.column_stack([1-proba, proba])
            
        def predict(self, X):
            proba = self.model.predict(X, verbose=0)
            return (proba > 0.5).astype(int).ravel()
        
    
    return NN
    
# One-dimensional convolutional classifier.
class KerasCNN1D:
    def __init__(self, n_features):
        self.n_features = n_features
        # Build and compile model
        inp = keras.Input(shape=(n_features, 1))
        x = keras.layers.Conv1D(64, 3, activation="relu")(inp)
        x = keras.layers.Conv1D(32, 3, activation="relu")(x)
        x = keras.layers.GlobalMaxPooling1D()(x)
        x = keras.layers.Dense(64, activation="relu")(x)
        x = keras.layers.Dropout(0.3)(x)
        out = keras.layers.Dense(1, activation="sigmoid")(x)
        self.model = keras.Model(inp, out)
        self.model.compile(
            optimizer="adam", 
            loss="binary_crossentropy",
            metrics=['accuracy']
        )
        self.history = None
        
    def fit(self, X, y, validation_split=0.1, **kwargs):
        Xr = X.reshape((-1, self.n_features, 1))
        cb = [keras.callbacks.EarlyStopping(
            patience=getattr(CFG, 'cnn_patience', 5),
            restore_best_weights=True,
            monitor="val_loss" if validation_split > 0 else "loss"
        )]
        
        history_obj = self.model.fit(
            Xr, y, 
            epochs=kwargs.pop('epochs', getattr(CFG, 'cnn_epochs', 25)), 
            batch_size=kwargs.pop('batch_size', getattr(CFG, 'cnn_batch', 256)),
            verbose=kwargs.pop('verbose', 0), 
            validation_split=validation_split, 
            callbacks=cb,
            **kwargs
        )
        
        # Store history dictionary
        self.history = history_obj.history
        return history_obj
        
    def predict_proba(self, X):
        Xr = X.reshape((-1, self.n_features, 1))
        p = self.model.predict(Xr, verbose=0).ravel()
        return np.vstack([1-p, p]).T
        
    def predict(self, X):
        proba = self.predict_proba(X)[:, 1]  # Use fraud probability
        return (proba > 0.5).astype(int)


def get_classifier(name: str):
    name = name.lower()
    
    if name == "logreg":
        return LogisticRegression(max_iter=1000, n_jobs=-1, class_weight="balanced")
    
    if name == "rf":
        # Read the CURRENT global seed fresh (same pattern as XGB) so RF varies
        # per run when the runner sets CFG.random_state = run_seed before fitting.
        current_seed = int(getattr(CFG, "random_state", 42))
        print(f"RF_SEED: {current_seed}")
        return RandomForestClassifier(
            n_estimators=int(getattr(CFG, 'rf_n_estimators', 300)),
            max_depth=getattr(CFG, 'rf_max_depth', None),
            n_jobs=int(getattr(CFG, 'rf_n_jobs', -1)),
            class_weight=getattr(CFG, 'rf_class_weight', 'balanced_subsample'),
            random_state=current_seed
        )
    
    if name == "dt":
        return DecisionTreeClassifier(
            max_depth=getattr(CFG, 'dt_max_depth', None),
            min_samples_leaf=getattr(CFG, 'dt_min_samples_leaf', 1),
            class_weight=getattr(CFG, 'dt_class_weight', 'balanced'),
            random_state=getattr(CFG, 'random_state', 42)
        )
    
    if name == "xgb":
        # Read the CURRENT global seed (do NOT reload config anywhere)
        current_seed = int(getattr(CFG, "random_state", 42))
    
        # Debug (keep it simple + accurate)
        print(f"XGB_SEED: {current_seed}")
    
        # Build params (single source of truth = CFG)
        params = {
            "n_estimators": int(getattr(CFG, "xgb_n_estimators", 400)),
            "max_depth": int(getattr(CFG, "xgb_max_depth", 6)),
            "learning_rate": float(getattr(CFG, "xgb_learning_rate", 0.05)),
            "subsample": float(getattr(CFG, "xgb_subsample", 0.9)),
            "colsample_bytree": float(getattr(CFG, "xgb_colsample_bytree", 0.9)),
            "reg_lambda": float(getattr(CFG, "xgb_reg_lambda", 1.0)),
            "n_jobs": int(getattr(CFG, "xgb_n_jobs", -1)),
            "random_state": current_seed,     # only this (no extra seed param)
            "verbosity": 0,
            "enable_categorical": False,
        }
    
        # Optional params (only if present + not None)
        spw = getattr(CFG, "xgb_scale_pos_weight", None)
        if spw is not None:
            params["scale_pos_weight"] = float(spw)
    
        tm = getattr(CFG, "xgb_tree_method", None)
        if tm is not None:
            params["tree_method"] = tm
    
        return XGBClassifier(**params)

    
    if name == "cnn1d":
        # KerasCNN1D is a class, we need to return a function that creates instances
        return lambda n_features: KerasCNN1D(n_features)
    
    if name == "nn":
        # get_nn_classifier returns a class, we need to return a function that creates instances
        return lambda n_features: get_nn_classifier()(n_features)
        
    raise ValueError(f"Unknown classifier: {name}")
