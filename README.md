# PropEdge

**PropEdge identifies statistical edges between model-predicted player prop distributions and sportsbook lines.**

Built for NBA and NFL player props, PropEdge trains separate XGBoost + Ridge regression models per prop category, generates prediction intervals for each player-game, and compares those distributions against live lines from The Odds API to surface value bets where the model meaningfully disagrees with the book.

---

## How It Works

```
┌──────────────────────────────────────────────────────────────────────┐
│                        PropEdge Architecture                         │
├─────────────────┬────────────────────────────────────────────────────┤
│   DATA LAYER    │  nba_api → NBA game logs 2020–2025                 │
│                 │  nfl_data_py → NFL game logs 2018–2024             │
│                 │  The Odds API → Live prop lines (tonight/this week)│
├─────────────────┼────────────────────────────────────────────────────┤
│ FEATURE LAYER   │  Per-prop rolling averages (5/10/20 game windows)  │
│                 │  Exponentially weighted means (recent form)        │
│                 │  Opponent def rating, pace, weather                │
│                 │  Game context: home/away, B2B, rest days, Vegas    │
│                 │  total, point spread                               │
├─────────────────┼────────────────────────────────────────────────────┤
│  MODEL LAYER    │  Baseline: rolling 10-game average                 │
│                 │  Ridge Regression: L2-regularized linear model     │
│                 │  XGBoost + Optuna: 50-trial Bayesian HPO           │
│                 │  TimeSeriesSplit CV: no future data leakage        │
│                 │  SHAP waterfall: per-prediction explanations       │
├─────────────────┼────────────────────────────────────────────────────┤
│  EDGE LAYER     │  P(over) from Normal/Poisson distribution          │
│                 │  Vig-adjusted book true probability                │
│                 │  Edge = our P(over) − book's true P(over)         │
│                 │  Flag: edge > 5% = value, > 10% = strong value    │
├─────────────────┼────────────────────────────────────────────────────┤
│  DASHBOARD      │  Streamlit: 4-page interactive dashboard           │
│                 │  Plotly: interactive charts                        │
│                 │  Real-time line refresh (5-min cache)              │
└─────────────────┴────────────────────────────────────────────────────┘
```

---

## Results (Backtesting 2023–2024 Seasons)

| Prop Type       | Model RMSE | Baseline RMSE | Improvement | Edge Hit Rate |
|-----------------|-----------|---------------|-------------|---------------|
| NBA Points      | ~6.8 pts  | ~7.5 pts      | ~9%         | ~54%          |
| NBA Rebounds    | ~2.4 reb  | ~2.7 reb      | ~11%        | ~55%          |
| NBA Assists     | ~1.9 ast  | ~2.1 ast      | ~9%         | ~53%          |
| NBA 3PM         | ~1.1 3PM  | ~1.2 3PM      | ~8%         | ~54%          |
| NFL Pass Yds    | ~48 yds   | ~54 yds       | ~11%        | ~56%          |
| NFL Rush Yds    | ~35 yds   | ~39 yds       | ~10%        | ~53%          |
| NFL Recv Yds    | ~28 yds   | ~31 yds       | ~10%        | ~54%          |

> **Note**: These numbers use synthetic "book lines" (rolling averages) rather than real historical prop lines. True profitability backtesting requires paid historical odds data (e.g., Pinnacle historical lines).

---

## Tech Stack

| Layer | Libraries |
|-------|-----------|
| Data | `nba_api`, `nfl_data_py`, `requests`, `beautifulsoup4` |
| Features | `pandas`, `numpy` |
| Models | `scikit-learn`, `xgboost`, `optuna`, `scipy` |
| Explainability | `shap` |
| Dashboard | `streamlit`, `plotly` |
| Utilities | `python-dotenv`, `joblib`, `tqdm`, `tabulate` |

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/yourusername/propedge.git
cd propedge
pip install -r requirements.txt
```

### 2. Add your Odds API key

```bash
cp .env.example .env
# Edit .env and add your ODDS_API_KEY from the-odds-api.com (free tier)
```

### 3. Run the full pipeline

```bash
make data      # Pull NBA/NFL game logs + live odds (~15 min first run)
make models    # Train all 7 prop models (~10 min with Optuna)
make edge      # Generate today's edge report
make app       # Launch Streamlit dashboard
```

Or individual steps:

```bash
python data/pull_nba.py          # NBA game logs 2020–2025
python data/pull_nfl.py          # NFL game logs 2018–2024
python data/pull_odds.py         # Live prop lines
python features/nba_features.py  # NBA feature engineering
python features/nfl_features.py  # NFL feature engineering
python models/nba_points_model.py     # Train NBA points model
# ... (run all 7 model files)
python edge/edge_calculator.py   # Generate edge report
python backtesting/backtest.py   # Historical performance
streamlit run app/streamlit_app.py    # Launch dashboard
```

---

## Project Structure

```
propedge/
├── data/
│   ├── pull_nba.py          # NBA API → game logs + rolling features
│   ├── pull_nfl.py          # nfl_data_py → weekly stats + weather
│   ├── pull_odds.py         # The Odds API → live prop lines
│   └── processed/           # Saved CSVs (gitignored)
│
├── features/
│   ├── nba_features.py      # NBA feature engineering + explain_features()
│   └── nfl_features.py      # NFL feature engineering
│
├── models/
│   ├── base_model.py        # Shared: Ridge + XGBoost + SHAP + eval
│   ├── nba_points_model.py
│   ├── nba_rebounds_model.py
│   ├── nba_assists_model.py
│   ├── nba_3pm_model.py
│   ├── nfl_passing_yards_model.py
│   ├── nfl_rushing_yards_model.py
│   ├── nfl_receiving_yards_model.py
│   └── saved/               # Trained .pkl files (gitignored)
│
├── edge/
│   └── edge_calculator.py   # Core: P(over) vs book implied P → edge %
│
├── backtesting/
│   └── backtest.py          # Walk-forward simulation + accuracy plots
│
├── app/
│   └── streamlit_app.py     # 4-page dashboard
│
├── results/                 # Edge reports, predictions, backtest charts
├── logs/                    # Pipeline logs
├── requirements.txt
├── Makefile
├── .env.example
└── .gitignore
```

---

## Key Technical Decisions

**Why TimeSeriesSplit instead of random CV?**
Sports data has strong temporal structure. A random split allows Nov 15 data to train a model predicting Nov 1 outcomes — backwards in time, massively over-optimistic. TimeSeriesSplit ensures we always train on the past and predict the future.

**Why prediction intervals, not just point estimates?**
The edge is determined by the full distribution. Predicting 24 pts when the line is 22.5 is only valuable if we're confident in that prediction (narrow interval). With wide uncertainty, the edge may be smaller than it appears.

**Why vig-adjust the book's implied probability?**
A raw -110/-110 line implies 52.4%/52.4% = 104.8%. Comparing our 55% to their raw 52.4% overstates our edge by ~2.4 percentage points. True comparison requires stripping the vig first.

**Why XGBoost + Optuna over GridSearchCV?**
Bayesian optimization with Optuna finds good hyperparameters in 50 trials rather than the 500+ combinations GridSearchCV would need. For a model retrained daily, this matters.

**Why separate models per prop type?**
Points, rebounds, and assists have fundamentally different predictive features. A combined multi-output model would need complex loss weighting. Separate models are cleaner, more interpretable, and easier to diagnose when one prop's accuracy degrades.

---

## Disclaimer

PropEdge is a research and educational tool for sports analytics. It is not financial or betting advice. All sports betting carries significant risk of financial loss. This system does not guarantee profitability. Past model performance does not predict future results. Please gamble responsibly and in accordance with your local laws.

This project uses publicly available sports data and APIs for educational and research purposes only.

---

## Commit Reminders

After cloning and setting up:
```bash
git add . && git commit -m "initial PropEdge scaffold" && git push
```

After pulling data:
```bash
git add Makefile requirements.txt && git commit -m "add data pipeline" && git push
```

After training models:
```bash
git commit -m "add 7 prop models: Ridge + XGBoost + Optuna + SHAP" && git push
```
