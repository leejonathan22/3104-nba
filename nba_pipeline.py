import sqlite3
import pandas as pd
import numpy as np
from dagster import asset, Definitions, define_asset_job, ScheduleDefinition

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
    
    # Ensure game_id matches string type across both DataFrames
    games["game_id"] = games["game_id"].astype(str)
    odds["game_id"] = odds["game_id"].astype(str)

    # Filter for home team rows
    if "is_home" in games.columns:
        home_games = games[games["is_home"].isin([1, "1", True, "t", "T", "HOME"])].copy()
        if len(home_games) == 0:
            home_games = games.copy()
    else:
        home_games = games.copy()

    # Determine home win target (1 = Win, 0 = Loss)
    if "wl" in home_games.columns:
        home_games["home_win"] = home_games["wl"].astype(str).str.upper().eq("W").astype(int)
    else:
        home_games["home_win"] = 0

    # Merge home games with betting odds on game_id
    df = pd.merge(home_games, odds, on="game_id", how="inner")

    # Convert moneyline odds (price1) to implied win probability
    def ml_to_prob(ml):
        try:
            ml = float(ml)
            if ml < 0:
                return abs(ml) / (abs(ml) + 100)
            elif ml > 0:
                return 100 / (ml + 100)
        except (ValueError, TypeError):
            pass
        return 0.5

    if "price1" in df.columns:
        df["mkt_home_prob"] = (1-df["price1"].apply(ml_to_prob)).round(4)
    else:
        df["mkt_home_prob"] = 0.5

    # Compute rolling 10-game win rate for each team
    if "team_id" in df.columns:
        df["home_roll_win_rate"] = df.groupby("team_id")["home_win"].transform(
            lambda x: x.shift(1).rolling(10, min_periods=1).mean()
        ).fillna(0.5).round(3)
    else:
        df["home_roll_win_rate"] = 0.5

    # Fill missing values across numeric columns
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(0.0)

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