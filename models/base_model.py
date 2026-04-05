"""
PropEdge — Base Model Class
============================
## CURSOR WORKFLOW:
    # This module is imported by all 7 prop models — don't run directly
    # It provides shared training, evaluation, and SHAP logic

Shared base class for all PropEdge prediction models.
Encapsulates the train/evaluate/save pipeline so each prop-specific
model only needs to define its features and target.

## INTERVIEW TALKING POINT:
- We use three model tiers: Baseline (rolling average), Ridge (linear),
  XGBoost (non-linear ensemble). This lets us measure how much value
  the complex model adds over the simple one.
- If XGBoost only beats Ridge by 2% RMSE, the added complexity may not
  be worth the deployment/interpretability cost.
- Real books use ensembles of 5–10 models. We're building the same pattern.
- TimeSeriesSplit is non-negotiable for temporal data. Random splits are
  wrong and will give you falsely optimistic evaluation metrics.
"""

import logging
import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats
import joblib

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error

import xgboost as xgb
import optuna
import shap
from tabulate import tabulate

optuna.logging.set_verbosity(optuna.logging.WARNING)

log = logging.getLogger(__name__)

MODELS_DIR = Path("models/saved")
RESULTS_DIR = Path("results")


class PropModel:
    """
    Base class for all PropEdge prediction models.

    Each prop type (NBA points, NFL rushing yards, etc.) subclasses this
    and provides the feature columns and target column. The training,
    evaluation, and prediction logic is shared here.

    Why a class instead of functions?
    The model objects need to carry state (fitted models, scaler, feature names,
    training stats) so they can be saved and reloaded for inference in the
    Streamlit app without retraining.
    """

    def __init__(
        self,
        prop_name: str,
        sport: str,
        target_col: str,
        feature_cols: list[str],
        n_cv_splits: int = 5,
    ) -> None:
        """
        Initialize the base model.

        Args:
            prop_name: Human-readable prop name (e.g., "NBA Points")
            sport: "NBA" or "NFL"
            target_col: Column in the feature CSV to predict
            feature_cols: Feature column names (without metadata columns)
            n_cv_splits: Number of TimeSeriesSplit folds
        """
        self.prop_name = prop_name
        self.sport = sport
        self.target_col = target_col
        self.feature_cols = feature_cols
        self.n_cv_splits = n_cv_splits

        # These get populated after .train()
        self.baseline_model: Optional[dict] = None
        self.ridge_model: Optional[Pipeline] = None
        self.xgb_model: Optional[xgb.XGBRegressor] = None
        self.best_model_name: str = "xgboost"
        self.feature_importance: Optional[pd.DataFrame] = None
        self.training_stats: dict[str, Any] = {}
        self.prediction_std: float = 0.0  # Used for prediction intervals

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    def load_data(self, feature_path: Path) -> tuple[pd.DataFrame, pd.Series]:
        """
        Loads feature matrix from the processed data directory.

        Args:
            feature_path: Path to the feature CSV file

        Returns:
            Tuple of (X DataFrame, y Series)
        """
        if not feature_path.exists():
            raise FileNotFoundError(
                f"Feature file not found: {feature_path}\n"
                f"Run the feature engineering step first."
            )

        df = pd.read_csv(feature_path, low_memory=False)
        log.info(f"Loaded {len(df):,} rows from {feature_path}")

        # Identify available features (some may be missing from older data pulls)
        available = [c for c in self.feature_cols if c in df.columns]
        missing = [c for c in self.feature_cols if c not in df.columns]

        if missing:
            log.warning(f"Features missing from data (will be excluded): {missing}")

        self.feature_cols = available  # Update to only available features

        if self.target_col not in df.columns:
            raise ValueError(f"Target column '{self.target_col}' not in data")

        X = df[available].copy()
        y = df[self.target_col].copy()

        # Ensure numeric types
        for col in available:
            X[col] = pd.to_numeric(X[col], errors="coerce")

        X = X.dropna()
        y = y.loc[X.index]

        log.info(f"Feature matrix: {X.shape}, Target: {y.shape}")
        return X, y

    def baseline_predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Baseline prediction: rolling 10-game average.

        This is roughly what books use as their starting line before
        applying their own adjustments. We compare our complex models
        against this to measure the value of our feature engineering.

        Why rolling 10-game avg as baseline (not season avg)?
        - Books use recent form as their prior, not season average
        - A player who was injured and is returning needs recent-game context
        - We want the baseline to be a realistic "what books already know"

        Args:
            X: Feature DataFrame (must contain a rolling average column)

        Returns:
            Array of baseline predictions
        """
        # Find the best available rolling average feature to use as baseline
        baseline_candidates = [
            c for c in X.columns if "ROLL10" in c or "ROLL4" in c or "ROLL8" in c
        ]
        if not baseline_candidates:
            # Fallback: use any rolling feature
            baseline_candidates = [c for c in X.columns if "ROLL" in c or "EWM" in c]

        if not baseline_candidates:
            log.warning("No rolling average feature found for baseline — using column mean")
            return np.full(len(X), y.mean() if hasattr(self, '_train_mean') else 0.0)

        # Use the most relevant rolling average (matching the target stat name)
        target_prefix = self.target_col.split("_")[0] if "_" in self.target_col else self.target_col
        matching = [c for c in baseline_candidates
                    if target_prefix.upper() in c.upper()]
        col = matching[0] if matching else baseline_candidates[0]

        log.info(f"  Baseline uses: {col}")
        return X[col].fillna(X[col].median()).values

    def train_ridge(self, X: pd.DataFrame, y: pd.Series) -> Pipeline:
        """
        Trains a Ridge regression model with StandardScaler preprocessing.

        ## WHY Ridge instead of plain LinearRegression?
        Ridge adds L2 regularization: it penalizes large coefficients,
        which prevents overfitting when features are correlated.
        All our rolling averages are highly correlated (ROLL5 ≈ ROLL10)
        so Ridge is essential here. L1 (Lasso) would zero out correlated
        features entirely — we prefer Ridge which shrinks them.

        ## WHY StandardScaler?
        Ridge's penalty term is scale-sensitive. Without scaling, features
        with large values (minutes: 35) dominate over small ones (3PM: 2).
        StandardScaler puts all features on the same scale before Ridge
        applies its penalty.

        Args:
            X: Feature DataFrame
            y: Target Series

        Returns:
            Fitted sklearn Pipeline (scaler + ridge)
        """
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=1.0)),
        ])

        # TimeSeriesSplit: always train on past, evaluate on future
        # This is the ONLY correct way to cross-validate time series data.
        # ## WHY NOT random split?
        # Random split mixes future games into training. A model that "knows"
        # Nov 15 results when predicting Nov 1 outcomes is useless in production.
        tscv = TimeSeriesSplit(n_splits=self.n_cv_splits)
        cv_scores = cross_val_score(
            pipeline, X, y,
            cv=tscv,
            scoring="neg_mean_squared_error",
            n_jobs=-1,
        )
        rmse_scores = np.sqrt(-cv_scores)
        log.info(f"  Ridge CV RMSE: {rmse_scores.mean():.3f} ± {rmse_scores.std():.3f}")

        # Fit on full training data
        pipeline.fit(X, y)
        return pipeline

    def train_xgboost(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_trials: int = 50,
    ) -> xgb.XGBRegressor:
        """
        Trains an XGBoost model with Optuna Bayesian hyperparameter tuning.

        ## WHY XGBoost over RandomForest?
        - Sequential boosting: each tree corrects errors of previous trees
        - Better regularization (L1/L2 on weights)
        - Handles missing values natively
        - Generally outperforms RF for tabular sports data

        ## WHY Optuna over GridSearchCV?
        - Bayesian optimization: focuses trials on promising hyperparameter regions
        - Much faster than grid search (tries 50 vs 500+ combinations)
        - Handles continuous hyperparameter spaces (learning_rate: 0.001–0.3)
        - Prunes unpromising trials early (Median pruner)

        ## WHY TimeSeriesSplit for XGB too?
        Same reason as Ridge. Future data must never train the model.
        We use the LAST split as our validation set for early stopping.

        Args:
            X: Feature DataFrame
            y: Target Series
            n_trials: Number of Optuna hyperparameter trials

        Returns:
            Fitted XGBRegressor with optimal hyperparameters
        """
        tscv = TimeSeriesSplit(n_splits=self.n_cv_splits)

        # Use the last time-series fold as fixed train/val split for Optuna
        splits = list(tscv.split(X))
        train_idx, val_idx = splits[-1]
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 800),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                "random_state": 42,
                "n_jobs": -1,
                "verbosity": 0,
            }

            model = xgb.XGBRegressor(**params)
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
            preds = model.predict(X_val)
            return float(np.sqrt(mean_squared_error(y_val, preds)))

        log.info(f"  Running Optuna tuning ({n_trials} trials)...")
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        best_params = study.best_params
        best_params.update({"random_state": 42, "n_jobs": -1, "verbosity": 0})
        log.info(f"  Best XGB params: {best_params}")
        log.info(f"  Best CV RMSE: {study.best_value:.3f}")

        # Train final model on ALL data with best params
        final_model = xgb.XGBRegressor(**best_params)
        final_model.fit(X, y, verbose=False)

        return final_model

    def evaluate(
        self,
        model_name: str,
        predictions: np.ndarray,
        actuals: np.ndarray,
    ) -> dict[str, float]:
        """
        Computes evaluation metrics for a model's predictions.

        Metrics:
        - RMSE: Root Mean Squared Error — penalizes large errors more
        - MAE: Mean Absolute Error — average error in prop-unit terms
        - Coverage: % of actuals within our 80% prediction interval

        ## WHY track coverage?
        Prediction intervals are essential for edge detection. An 80%
        prediction interval should contain the actual value 80% of the time.
        If our coverage is 95% for an "80% interval," our intervals are
        too wide (conservative). If 60%, too narrow (overconfident).

        Args:
            model_name: Name for display (e.g., "XGBoost")
            predictions: Model predictions
            actuals: True observed values

        Returns:
            Dict of metric name → value
        """
        rmse = float(np.sqrt(mean_squared_error(actuals, predictions)))
        mae = float(mean_absolute_error(actuals, predictions))

        # Prediction interval coverage using residual std
        residuals = actuals - predictions
        residual_std = float(np.std(residuals))
        interval_80_low = predictions - 1.28 * residual_std
        interval_80_high = predictions + 1.28 * residual_std
        coverage = float(np.mean((actuals >= interval_80_low) & (actuals <= interval_80_high)))

        return {
            "model": model_name,
            "rmse": rmse,
            "mae": mae,
            "coverage_80pct": coverage,
            "residual_std": residual_std,
        }

    def train(self, feature_path: Path, n_optuna_trials: int = 50) -> None:
        """
        Full training pipeline: load data → train 3 models → evaluate → save.

        This is the main entry point for each model file.

        Args:
            feature_path: Path to feature CSV file
            n_optuna_trials: Optuna trials for XGBoost tuning
        """
        log.info(f"\n{'='*60}")
        log.info(f"Training {self.prop_name} model")
        log.info(f"{'='*60}")

        X, y = self.load_data(feature_path)

        # Store training mean for fallback baseline
        self._train_mean = float(y.mean())
        self.prediction_std = float(y.std())

        # ── Split: use last 20% as test set (chronologically) ─────────
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        log.info(f"Train: {len(X_train):,} rows | Test: {len(X_test):,} rows")

        results = []

        # ── Baseline: rolling average ──────────────────────────────────
        log.info("\n[1/3] Baseline (rolling average)...")
        baseline_preds_train = self.baseline_predict(X_train)
        baseline_preds_test = self.baseline_predict(X_test)
        baseline_metrics = self.evaluate("Baseline", baseline_preds_test, y_test.values)
        results.append(baseline_metrics)

        # ── Ridge regression ───────────────────────────────────────────
        log.info("\n[2/3] Ridge Regression...")
        self.ridge_model = self.train_ridge(X_train, y_train)
        ridge_preds = self.ridge_model.predict(X_test)
        ridge_metrics = self.evaluate("Ridge", ridge_preds, y_test.values)
        results.append(ridge_metrics)

        # Store residual std for prediction intervals from Ridge
        ridge_residuals = y_train.values - self.ridge_model.predict(X_train)
        self.ridge_residual_std = float(np.std(ridge_residuals))

        # ── XGBoost + Optuna ───────────────────────────────────────────
        log.info(f"\n[3/3] XGBoost (Optuna, {n_optuna_trials} trials)...")
        self.xgb_model = self.train_xgboost(X_train, y_train, n_trials=n_optuna_trials)
        xgb_preds = self.xgb_model.predict(X_test)
        xgb_metrics = self.evaluate("XGBoost", xgb_preds, y_test.values)
        results.append(xgb_metrics)

        # Store residual std for XGB prediction intervals
        xgb_residuals = y_train.values - self.xgb_model.predict(X_train)
        self.xgb_residual_std = float(np.std(xgb_residuals))

        # ── Print comparison table ─────────────────────────────────────
        self._print_comparison_table(results)
        self.training_stats = {m["model"]: m for m in results}

        # ── SHAP feature importance ────────────────────────────────────
        self._compute_shap_importance(X_test)

        # ── Save all models ────────────────────────────────────────────
        self.save()

        # Determine best model
        best = min(results, key=lambda r: r["rmse"])
        self.best_model_name = best["model"].lower().replace(" ", "_")
        log.info(f"\n✓ Best model: {best['model']} (RMSE={best['rmse']:.3f})")

    def predict(
        self,
        X: pd.DataFrame,
        return_interval: bool = True,
    ) -> pd.DataFrame:
        """
        Generates predictions with optional 80% prediction intervals.

        We return prediction intervals, not just point estimates, because:
        - The edge calculator needs a full distribution to compute probabilities
        - Point estimates alone don't tell us how confident we are
        - A prediction of "24 ± 3" vs "24 ± 8" implies very different edge sizes

        ## WHY 80% intervals (not 95%)?
        We use 80% intervals because we need a range that's narrow enough
        to be useful for edge detection. A 95% interval for NBA points would
        be roughly ±16 points — too wide to detect a 0.5 point edge.
        80% (±1.28σ) gives a better signal/noise tradeoff.

        Args:
            X: Feature DataFrame
            return_interval: Whether to include 80% prediction interval

        Returns:
            DataFrame with columns: prediction, lower_80, upper_80
        """
        if self.xgb_model is None:
            raise RuntimeError("Model not trained yet. Call .train() first.")

        preds = self.xgb_model.predict(X[self.feature_cols])
        result = pd.DataFrame({"prediction": preds}, index=X.index)

        if return_interval:
            std = self.xgb_residual_std if hasattr(self, "xgb_residual_std") else self.prediction_std
            result["lower_80"] = preds - 1.28 * std
            result["upper_80"] = preds + 1.28 * std
            result["pred_std"] = std

        return result

    def prob_over_line(self, prediction: float, line: float) -> float:
        """
        Computes the probability that the actual outcome exceeds the given line.

        This is the core of edge detection. Using our prediction as the mean
        and our historical residual std as the distribution width, we model
        the outcome distribution as approximately Normal and compute P(X > line).

        ## WHY Normal distribution?
        Player prop outcomes are roughly normally distributed around their
        rolling average (Central Limit Theorem — they're sums of per-play
        contributions). This isn't perfect, but it's a reasonable first
        approximation. Better: use empirical quantile regression (future work).

        Args:
            prediction: Our model's point prediction
            line: The sportsbook's prop line

        Returns:
            Probability that actual outcome > line (0 to 1)
        """
        std = self.xgb_residual_std if hasattr(self, "xgb_residual_std") else self.prediction_std
        if std <= 0:
            return float(prediction > line)

        # scipy.stats.norm.sf = survival function = P(X > x)
        return float(stats.norm.sf(line, loc=prediction, scale=std))

    def _compute_shap_importance(self, X_test: pd.DataFrame) -> None:
        """
        Computes SHAP values for the XGBoost model.

        SHAP (SHapley Additive exPlanations) gives each feature a contribution
        value for each prediction. Unlike feature importance from tree splits,
        SHAP values are theoretically grounded (game theory) and directional.

        ## INTERVIEW TALKING POINT:
        - SHAP tells us not just WHAT features matter but HOW they affect predictions
        - A positive SHAP value for OPP_DEF_RATING means bad defense → higher prediction
        - This is how you'd explain a specific prediction to a bettor or stakeholder
        - TreeExplainer is O(n * features) — fast for tree models

        Args:
            X_test: Test set features for SHAP computation
        """
        if self.xgb_model is None:
            return

        try:
            log.info("  Computing SHAP values...")
            explainer = shap.TreeExplainer(self.xgb_model)
            # Use sample for speed (SHAP on full test set can be slow)
            sample = X_test[self.feature_cols].sample(
                min(500, len(X_test)), random_state=42
            )
            shap_values = explainer.shap_values(sample)

            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            self.feature_importance = pd.DataFrame({
                "feature": self.feature_cols,
                "mean_abs_shap": mean_abs_shap,
            }).sort_values("mean_abs_shap", ascending=False)

            log.info("  Top 5 features by SHAP:")
            for _, row in self.feature_importance.head(5).iterrows():
                log.info(f"    {row['feature']}: {row['mean_abs_shap']:.4f}")

        except Exception as e:
            log.warning(f"  SHAP computation failed: {e}")

    def _print_comparison_table(self, results: list[dict]) -> None:
        """
        Prints a formatted model comparison table.

        Args:
            results: List of metric dicts from evaluate()
        """
        table_data = []
        for r in results:
            table_data.append([
                r["model"],
                f"{r['rmse']:.3f}",
                f"{r['mae']:.3f}",
                f"{r['coverage_80pct']:.1%}",
            ])

        print(f"\n{'='*55}")
        print(f"MODEL COMPARISON — {self.prop_name}")
        print(f"{'='*55}")
        print(tabulate(
            table_data,
            headers=["Model", "RMSE", "MAE", "80% Coverage"],
            tablefmt="rounded_outline",
        ))
        print(f"\nRMSE units = {self.target_col} units")
        print(f"Coverage = % of actuals within 80% prediction interval")

    def save(self) -> None:
        """Saves all trained models to disk."""
        slug = self.prop_name.lower().replace(" ", "_")
        path = MODELS_DIR / f"{slug}_model.pkl"
        joblib.dump(self, path)
        log.info(f"  ✓ Model saved → {path}")

    @classmethod
    def load(cls, prop_name: str) -> "PropModel":
        """
        Loads a previously trained model from disk.

        Args:
            prop_name: Human-readable prop name (must match what was saved)

        Returns:
            Loaded PropModel instance
        """
        slug = prop_name.lower().replace(" ", "_")
        path = MODELS_DIR / f"{slug}_model.pkl"
        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}. Run make models first.")
        return joblib.load(path)
