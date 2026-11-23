import sqlite3
import pandas as pd
import numpy as np
from dagster import asset, Definitions, define_asset_job, ScheduleDefinition

def ml_to_prob(ml):
    """American moneyline -> implied probability (includes vig)."""
    try:
        ml = float(ml)
        if ml < 0:
            return abs(ml) / (abs(ml) + 100)
        elif ml > 0:
            return 100 / (ml + 100)
    except (ValueError, TypeError):
        pass
    return np.nan

# Step 1: Ingest Raw CSV Data (foring game_id to string)
@asset
def raw_nba_data():
    games = pd.read_csv("data/nba_games_all.csv", dtype={"game_id": str})
    moneyline = pd.read_csv("data/nba_betting_money_line.csv", dtype={"game_id": str})
    return {"games": games, "moneyline": moneyline}


# Step 2: Clean Data & Compute Features
@asset
def cleaned_nba_features(raw_nba_data):
    games = raw_nba_data["games"].copy()
    odds = raw_nba_data["moneyline"].copy()
    games["game_id"] = games["game_id"].astype(str)
    odds["game_id"] = odds["game_id"].astype(str)

    if "game_date" in games.columns:
        games["game_date"] = pd.to_datetime(games["game_date"], errors="coerce")
        games = games.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    games["win"] = games["wl"].astype(str).str.upper().eq("W").astype(int)

    # Rolling 10-game win rate per team over ALL its games (home + away),
    # shifted so a game never sees its own result
    games["roll_win_rate"] = (
        games.groupby("team_id")["win"]
        .transform(lambda x: x.shift(1).rolling(10, min_periods=1).mean())
        .fillna(0.5)
        .round(3)
    )

    # Filter for home team rows
    if "is_home" in games.columns:
        home_games = games[games["is_home"].isin([1, "1", True, "t", "T", "HOME"])].copy()
    else:
        home_games = games.copy()
    home_games = home_games.drop_duplicates("game_id")
    home_games["home_win"] = home_games["win"]
    home_games["home_roll_win_rate"] = home_games["roll_win_rate"]

    # Convert each book's prices to probabilities, then average across books.
    odds["away_raw"] = odds["price1"].apply(ml_to_prob)
    has_p2 = "price2" in odds.columns
    if has_p2:
        odds["home_raw"] = odds["price2"].apply(ml_to_prob)
    agg = {"away_raw": "mean", "price1": "median"}
    if has_p2:
        agg.update({"home_raw": "mean", "price2": "median"})
    odds_game = odds.groupby("game_id", as_index=False).agg(agg)

    if has_p2:
        # Remove the vig by normalizing both sides to sum to 1
        total = odds_game["home_raw"] + odds_game["away_raw"]
        odds_game["mkt_home_prob"] = (odds_game["home_raw"] / total).round(4)
        odds_game["home_ml"] = odds_game["price2"]  # used for ROI in backtest
    else:
        odds_game["mkt_home_prob"] = (1 - odds_game["away_raw"]).round(4)
        odds_game["home_ml"] = np.nan

    keep = [c for c in ["game_id", "game_date", "season_year", "team_id",
                        "home_win", "home_roll_win_rate"] if c in home_games.columns]
    df = pd.merge(home_games[keep],
                  odds_game[["game_id", "mkt_home_prob", "home_ml"]],
                  on="game_id", how="inner")
    df = df.dropna(subset=["mkt_home_prob"])
    if "game_date" in df.columns:
        df = df.sort_values("game_date").reset_index(drop=True)

    print(f"Games after dedupe/merge: {len(df)}")
    return df
    
# Step 3: SQLite Database Loading
@asset
def nba_database(cleaned_nba_features):
    conn = sqlite3.connect("data/nba_analytics.db")
    cleaned_nba_features.to_sql(
        name="nba_game_features",
        con=conn,
        if_exists="replace",
        index=False
    )
    conn.close()
    return "Database updated in data/nba_analytics.db"


# Dagster Execution & Schedule Definitions
nba_job = define_asset_job(name="nba_pipeline_job")
weekly_schedule = ScheduleDefinition(job=nba_job, cron_schedule="0 8 * * 1")

defs = Definitions(
    assets=[raw_nba_data, cleaned_nba_features, nba_database],
    schedules=[weekly_schedule]
)