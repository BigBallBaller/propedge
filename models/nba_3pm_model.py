"""
PropEdge — NBA 3-Pointers Made Model
========================================
## CURSOR WORKFLOW:
    cd ~/Desktop/propedge
    python models/nba_3pm_model.py
    # Input:  data/processed/nba_features_3pm.csv
    # Output: models/saved/nba_3pm_model.pkl
    # Runtime: ~2–4 min

3-pointers made is the MOST VOLATILE of all standard NBA props.
A 40% 3-point shooter attempting 6 threes per game has a binomial
distribution: P(makes exactly k) = C(6,k) * 0.4^k * 0.6^(6-k)

This means on any given night:
  0 made: ~4.7%
  1 made: 18.7%
  2 made: 31.1% ← most common
  3 made: 27.6%
  4 made: 13.8%
  5 made: 3.7%
  6 made: ~0.4%

The high variance means our prediction intervals are wide, and "edges"
need to be larger to be meaningful. A 5% edge on 3PM is less valuable
than a 5% edge on points because of this inherent volatility.

## INTERVIEW TALKING POINT:
- For highly volatile props (3PM, steals, blocks), prediction intervals
  matter MORE than point estimates. An accurate distribution is key.
- Consider using a Poisson or negative binomial regression instead of
  linear regression for count data like 3PM. We stick with XGBoost
  for consistency, but this is a legitimate methodological improvement.
- 3PA (attempts) is far more predictive than any efficiency metric.
  A player attempting 8 threes will make more than one attempting 3,
  even if the latter has a higher percentage.
"""

import logging
from pathlib import Path

import pandas as pd
import numpy as np
from scipy import stats

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.base_model import PropModel
from features.nba_features import THREEPM_FEATURES

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

FEATURE_PATH = Path("data/processed/nba_features_3pm.csv")
RESULTS_PATH = Path("results/nba_3pm_predictions.csv")


class ThreePMModel(PropModel):
    """
    Extended model for 3-pointers made with count-distribution aware
    prediction intervals.

    3PM follows a binomial distribution more closely than normal —
    we override prob_over_line() to use a better approximation.
    """

    def prob_over_line(self, prediction: float, line: float) -> float:
        """
        Overrides base prob_over_line to use a Poisson approximation.

        For count data like 3PM where the values cluster near 0–5,
        the Normal approximation breaks down (it assigns probability
        to negative values, which is impossible for a count stat).

        A Poisson distribution with lambda = prediction is a better fit.
        P(3PM > line) = 1 - P(3PM <= floor(line)) using Poisson CDF.

        Args:
            prediction: Our predicted mean 3PM
            line: Sportsbook line (e.g., 2.5)

        Returns:
            Probability of going OVER the line
        """
        if prediction <= 0:
            return 0.0

        # For half-point lines (2.5), we need P(X >= 3) = 1 - P(X <= 2)
        # for whole-number lines (3), books typically price at -115/-105
        # meaning they already shade toward the under, so we just use floor
        threshold = int(np.floor(line))

        # Poisson CDF: P(X <= threshold)
        prob_under_or_equal = float(stats.poisson.cdf(threshold, mu=prediction))
        return 1.0 - prob_under_or_equal


def main() -> None:
    """Train and evaluate the NBA 3-pointers made prop model."""

    model = ThreePMModel(
        prop_name="NBA 3PM",
        sport="NBA",
        target_col="FG3M",
        feature_cols=list(THREEPM_FEATURES.keys()),
        n_cv_splits=5,
    )

    model.train(FEATURE_PATH, n_optuna_trials=50)

    try:
        df = pd.read_csv(FEATURE_PATH)
        available = [c for c in model.feature_cols if c in df.columns]
        X = df[available].dropna()
        preds_df = model.predict(X)

        for col in ["PLAYER_ID", "PLAYER_NAME", "GAME_DATE", "OPPONENT"]:
            if col in df.columns:
                preds_df[col] = df.loc[X.index, col].values

        preds_df["prop_type"] = "3pm"
        preds_df["sport"] = "NBA"
        preds_df.to_csv(RESULTS_PATH, index=False)
        log.info(f"Predictions saved → {RESULTS_PATH}")

    except Exception as e:
        log.warning(f"Could not save predictions: {e}")

    print("\n## INTERVIEW TALKING POINT:")
    print("  • 3PM is binomial data — Poisson approximation beats Normal for prob_over_line.")
    print("  • FG3A (attempts) is the dominant feature by SHAP — volume >> efficiency.")
    print("  • Wide prediction intervals mean 3PM needs large edges (>8%) to bet confidently.")


if __name__ == "__main__":
    main()
