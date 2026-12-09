# NBA Win Probability Model vs. Betting Markets

CSE 3104 final project by Jonathan Lee and Ben Shonfeld.

We built a logistic regression model that predicts NBA home team win probability using only team stats (recent form, point differential, rest days, back-to-backs). Then we compared it to the probabilities implied by sportsbook moneylines, and backtested whether betting on games where our model disagreed with the market would have made money.

## Repo structure

```
data/
  nba_games_all.csv              # raw game results (2 rows per game, one per team)
  nba_betting_money_line.csv     # raw moneyline odds (1 row per sportsbook per game)
  nba_analytics.db               # SQLite db created by the pipeline
pipeline.py      # Dagster pipeline: load CSVs, clean, build features, save to SQLite
train_model.py   # time-based train/test split, trains model, saves predictions to db
backtest.py      # betting backtest on test games
charts.py        # makes all the graphs + prints the stats used in our report
queries.py       # SQL sanity checks (game count, market prob vs actual win rate)
```

## Setup

Python 3.10+ recommended.

```
git clone https://github.com/leejonathan22/3104-nba.git
cd 3104-nba
pip install pandas numpy scikit-learn matplotlib dagster dagster-webserver

dagster asset materialize -f nba_pipeline.py --select "*"
python train_model.py
python backtest.py
python charts.py
python queries.py
