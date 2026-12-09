# NBA Win Probability Model vs. Betting Markets

CSE 3104 final project by Jonathan Lee and Ben Shonfeld.

We built a logistic regression model that predicts NBA home team win probability using only team stats (recent form, point differential, rest days, back-to-backs). Then we compared it to the probabilities implied by sportsbook moneylines, and backtested whether betting on games where our model disagreed with the market would have made money.

## Repo structure

```
data/
  nba_games_all.csv              # raw game results (2 rows per game, one per team)
  nba_betting_money_line.csv     # raw moneyline odds (1 row per sportsbook per game)
  nba_analytics.db               # SQLite db created by the pipeline (not in repo)
nba_pipeline.py  # Dagster pipeline: load CSVs, clean, build features, save to SQLite
train_model.py   # time-based train/test split, trains model, saves predictions to db
backtest.py      # betting backtest on test games
charts.py        # makes all the graphs + prints the stats used in our report
query_db.py      # SQL sanity checks (game count, market prob vs actual win rate)
```

## Setup

Python 3.10+ recommended.

```
git clone https://github.com/leejonathan22/3104-nba.git
cd 3104-nba
pip install pandas numpy scikit-learn matplotlib dagster dagster-webserver
```

Both raw CSVs are already in `data/`.

## Reproducing our results

Run these in order from the repo root. Each step reads what the previous one wrote to `data/nba_analytics.db`.

**1. Build the database (Dagster pipeline)**

```
dagster asset materialize -f nba_pipeline.py --select "*"
```

This runs 3 assets in order: `raw_nba_data` -> `cleaned_nba_features` -> `nba_database`. The output is the `nba_game_features` table in `data/nba_analytics.db`.

To see the pipeline in the Dagster UI instead:

```
dagster dev -f nba_pipeline.py
```

Then open http://localhost:3000 and click "Materialize all". The pipeline also has a weekly schedule (Mondays 8am) but it doesn't need to be turned on to reproduce anything.

**2. Train the model**

```
python train_model.py
```

Sorts games by date, uses the first 80% for training and the last 20% for testing, and fits a logistic regression on 8 team stat features (no odds). Prints accuracy and log loss for the model vs. the market on the test set, then writes `model_home_prob` and `is_test` back to the db.

Note: rerunning the pipeline overwrites the table, so you have to rerun `train_model.py` after it.

**3. Backtest**

```
python backtest.py
```

Bets $100 on the home team whenever our model's probability is more than 5 points above the market's. Test games only. Prints bets placed, win rate, break-even win rate, profit, and ROI.

**4. Charts and report stats**

```
python charts.py
```

Saves these to the repo root:

| File | What it shows |
|---|---|
| `roi.png` | ROI of 3 strategies with 95% bootstrap intervals |
| `cumulative_profit.png` | Running profit of the model's bets over time |
| `calibration.png` | Predicted vs. actual win rate, model vs. sportsbooks |
| `dedupe.png` | Raw odds rows vs. games after cleaning |
| `iterations.png` | Log loss across our 3 model versions |

It also prints the strategy ROIs, an edge threshold sweep, calibration tables, and log loss numbers. Note: the v1 and v2 log loss values in `iterations.png` are hardcoded from earlier versions of the model. Only v3 is recomputed.

**5. SQL checks (optional)**

```
python query_db.py
```

Prints the total game count and the market implied probability vs. actual home win rate by favorite tier.

## Notes

- Results should come out the same on every run. Logistic regression is deterministic and the bootstrap uses a fixed seed (`default_rng(0)`).
- Market probability = average implied probability across sportsbooks, with the vig removed so home + away = 1.
- Rolling stats use `shift(1)`, so a game's features only use games played before it (no leakage).
- If a test game has missing or invalid home odds, the backtest uses the no-vig fair odds for that game instead.
