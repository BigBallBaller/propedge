# PropEdge Makefile
# Run targets in order: make data → make models → make edge → make app
# All targets log to logs/<target>.log

.PHONY: all data models edge app backtest clean help

PYTHON := python3
LOG_DIR := logs
RESULTS_DIR := results

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}'

# ── Data pipeline ──────────────────────────────────────────────────────────
data: data-nba data-nfl data-odds  ## Pull all data sources

data-nba:  ## Pull NBA game logs 2020–2025
	@echo "▶ Pulling NBA data..."
	@mkdir -p $(LOG_DIR)
	$(PYTHON) data/pull_nba.py 2>&1 | tee $(LOG_DIR)/pull_nba.log
	@echo "✓ NBA data saved to data/processed/nba_gamelogs.csv"

data-nfl:  ## Pull NFL game logs 2018–2024
	@echo "▶ Pulling NFL data..."
	$(PYTHON) data/pull_nfl.py 2>&1 | tee $(LOG_DIR)/pull_nfl.log
	@echo "✓ NFL data saved to data/processed/nfl_gamelogs.csv"

data-odds:  ## Pull current prop lines from Odds API
	@echo "▶ Pulling live odds..."
	$(PYTHON) data/pull_odds.py 2>&1 | tee $(LOG_DIR)/pull_odds.log
	@echo "✓ Lines saved to data/processed/current_lines.csv"

# ── Feature engineering ────────────────────────────────────────────────────
features: features-nba features-nfl  ## Engineer all feature sets

features-nba:  ## Build NBA feature matrix
	$(PYTHON) features/nba_features.py 2>&1 | tee $(LOG_DIR)/features_nba.log

features-nfl:  ## Build NFL feature matrix
	$(PYTHON) features/nfl_features.py 2>&1 | tee $(LOG_DIR)/features_nfl.log

# ── Model training ─────────────────────────────────────────────────────────
models: models-nba models-nfl  ## Train all 7 prop models

models-nba:  ## Train NBA points/rebounds/assists/3PM models
	@echo "▶ Training NBA models..."
	$(PYTHON) models/nba_points_model.py 2>&1 | tee $(LOG_DIR)/model_nba_pts.log
	$(PYTHON) models/nba_rebounds_model.py 2>&1 | tee $(LOG_DIR)/model_nba_reb.log
	$(PYTHON) models/nba_assists_model.py 2>&1 | tee $(LOG_DIR)/model_nba_ast.log
	$(PYTHON) models/nba_3pm_model.py 2>&1 | tee $(LOG_DIR)/model_nba_3pm.log

models-nfl:  ## Train NFL passing/rushing/receiving models
	@echo "▶ Training NFL models..."
	$(PYTHON) models/nfl_passing_yards_model.py 2>&1 | tee $(LOG_DIR)/model_nfl_pass.log
	$(PYTHON) models/nfl_rushing_yards_model.py 2>&1 | tee $(LOG_DIR)/model_nfl_rush.log
	$(PYTHON) models/nfl_receiving_yards_model.py 2>&1 | tee $(LOG_DIR)/model_nfl_recv.log

# ── Edge detection ─────────────────────────────────────────────────────────
edge: data-odds  ## Generate today's edge report (requires fresh odds)
	@echo "▶ Running edge calculator..."
	$(PYTHON) edge/edge_calculator.py 2>&1 | tee $(LOG_DIR)/edge.log
	@echo "✓ Edge report saved to results/edge_report.csv"

# ── Backtesting ────────────────────────────────────────────────────────────
backtest:  ## Run historical backtest (2023–2024 seasons)
	@echo "▶ Running backtest (this takes a few minutes)..."
	$(PYTHON) backtesting/backtest.py 2>&1 | tee $(LOG_DIR)/backtest.log
	@echo "✓ Backtest results saved to results/"

# ── Dashboard ──────────────────────────────────────────────────────────────
app:  ## Launch Streamlit dashboard on port 8501
	@echo "▶ Starting PropEdge dashboard..."
	@echo "   Open: http://localhost:8501"
	streamlit run app/streamlit_app.py --server.port 8501

# ── Utilities ──────────────────────────────────────────────────────────────
install:  ## Install all Python dependencies
	pip install -r requirements.txt

clean:  ## Remove cached data and model artifacts (keeps results)
	@echo "Cleaning cached files..."
	find . -name "*.pyc" -delete
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	rm -f data/processed/*.csv
	rm -f models/saved/*.pkl
	@echo "✓ Cache cleared. Run 'make data && make models' to rebuild."

all: data models edge  ## Full pipeline: data + models + edge report
