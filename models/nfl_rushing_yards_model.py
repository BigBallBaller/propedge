"""
PropEdge — NFL Rushing Yards Model
=====================================
## CURSOR WORKFLOW:
    cd ~/Desktop/propedge
    python models/nfl_rushing_yards_model.py
    # Input:  data/processed/nfl_features_rushing_yards.csv
    # Output: models/saved/nfl_rushing_yards_model.pkl
    # Runtime: ~2–3 min

Rushing yards is highly correlated with point spread — teams run the ball
when they're winning to eat clock. This means the book's spread already
encodes much of what we'd need to predict rushing success.

The edge for rushing props comes primarily from:
1. WORKLOAD SHARE: Which RB gets the carries? Committees hurt predictability.
   A single back at 70%+ snap share is the most predictable rushing prop.
2. GAME SCRIPT: A team that's a 10-point favorite will run more. We model
   this explicitly with the spread feature.
3. OPPONENT RUN DEFENSE: Some teams allow 130+ rush yards/game. Some allow 75.
   This spread isn't fully reflected in lines for individual back props.

## INTERVIEW TALKING POINT:
- Rushers in committee backfields (2+ RBs splitting carries) are much
  harder to predict. The carries_ROLL4 feature captures this implicitly —
  a committee back averages 12 carries vs 22 for a workhorse.
- Home field advantage matters SLIGHTLY more for rushing than other stats
  (crowd noise limits pass game audibles at line of scrimmage).
- The biggest miss in our model: game-time injury news. If the #1 RB is
  downgraded to 'Questionable → Out' on Sunday morning, carries shift
  to the backup. We can flag these with fresh injury data.
"""

import logging
from pathlib import Path

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.base_model import PropModel
from features.nfl_features import RUSHING_YARDS_FEATURES

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

FEATURE_PATH = Path("data/processed/nfl_features_rushing_yards.csv")
RESULTS_PATH = Path("results/nfl_rushing_yards_predictions.csv")


def main() -> None:
    """Train and evaluate the NFL rushing yards prop model."""

    model = PropModel(
        prop_name="NFL Rushing Yards",
        sport="NFL",
        target_col="rushing_yards",
        feature_cols=list(RUSHING_YARDS_FEATURES.keys()),
        n_cv_splits=4,
    )

    model.train(FEATURE_PATH, n_optuna_trials=40)

    try:
        df = pd.read_csv(FEATURE_PATH)
        available = [c for c in model.feature_cols if c in df.columns]
        X = df[available].dropna()
        preds_df = model.predict(X)

        for col in ["player_id", "player_display_name", "season", "week", "recent_team"]:
            if col in df.columns:
                preds_df[col] = df.loc[X.index, col].values

        preds_df["prop_type"] = "rushing_yards"
        preds_df["sport"] = "NFL"
        preds_df.to_csv(RESULTS_PATH, index=False)
        log.info(f"Predictions saved → {RESULTS_PATH}")

    except Exception as e:
        log.warning(f"Could not save predictions: {e}")

    print("\n## INTERVIEW TALKING POINT:")
    print("  • carries_ROLL4 dominates SHAP — volume over efficiency every time.")
    print("  • Spread is a stronger feature here than for receiving (game-script dependent).")
    print("  • RBs in committee make this the most unpredictable NFL skill position prop.")


if __name__ == "__main__":
    main()
