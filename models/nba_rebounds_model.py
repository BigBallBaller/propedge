"""
PropEdge — NBA Rebounds Model
================================
## CURSOR WORKFLOW:
    cd ~/Desktop/propedge
    python models/nba_rebounds_model.py
    # Input:  data/processed/nba_features_rebounds.csv
    # Output: models/saved/nba_rebounds_model.pkl
    # Runtime: ~2–4 min

Rebounds are more predictable than points because they depend less on
hot/cold shooting streaks. A center who averages 10 rebounds consistently
does so through positioning and effort — skills that are stable game-to-game.

The key edge for rebounds: when a team's primary rebounder is healthy and
the backup center is inactive (foul trouble, injury), the main player
gobbles up boards that would normally be shared.

## INTERVIEW TALKING POINT:
- Rebounds have LOWER RMSE relative to their mean than points, making
  them slightly more predictable. RMSE ~2.5 on a 6 reb/game average
  is relatively better precision than RMSE 6.5 on 20 pts/game.
- The opponent rebound rate allowed feature is underused by books —
  most lines don't adjust sufficiently for teams that foul aggressively
  (more missed FTs = more rebound opportunities).
- Minutes is everything. A center in foul trouble gets yanked — missing
  lineup data is the biggest source of error in our model.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.base_model import PropModel
from features.nba_features import REBOUNDS_FEATURES

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

FEATURE_PATH = Path("data/processed/nba_features_rebounds.csv")
RESULTS_PATH = Path("results/nba_rebounds_predictions.csv")


def main() -> None:
    """Train and evaluate the NBA rebounds prop model."""

    model = PropModel(
        prop_name="NBA Rebounds",
        sport="NBA",
        target_col="REB",
        feature_cols=list(REBOUNDS_FEATURES.keys()),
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

        preds_df["prop_type"] = "rebounds"
        preds_df["sport"] = "NBA"
        preds_df.to_csv(RESULTS_PATH, index=False)
        log.info(f"Predictions saved → {RESULTS_PATH}")

    except Exception as e:
        log.warning(f"Could not save predictions: {e}")

    print("\n## INTERVIEW TALKING POINT:")
    print("  • Rebounds edge often comes from the OREB vs DREB distinction.")
    print("  • Offensive rebounds are volatile (effort + opportunity) — separate models may help.")
    print("  • Pace-adjusted rebound rate is a better predictor than raw rebound count.")


if __name__ == "__main__":
    main()
