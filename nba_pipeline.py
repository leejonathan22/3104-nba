import sqlite3
import numpy as np
import pandas as pd
from dagster import asset, Definitions, define_asset_job, ScheduleDefinition


#convert american odds to implied probability
#returns NaN if odds are missing or between -100 and 100
def ml_to_prob(ml):
    try:
        ml = float(ml)
    except (ValueError, TypeError):
        return np.nan

    if ml <= -100:
        return -ml / (-ml + 100)
    elif ml >= 100:
        return 100 / (ml + 100)
    else:
        return np.nan


#avg over a team's last 10 games excluding current one
def rolling_past10(games, col):
    return games.groupby("team_id")[col].transform(
        lambda x: x.shift(1).rolling(10, min_periods=1).mean()
    )


#step 1:load raw csvs
@asset
def raw_nba_data():
    games = pd.read_csv("data/nba_games_all.csv", dtype={"game_id": str})
    odds = pd.read_csv("data/nba_betting_money_line.csv", dtype={"game_id": str})
    return {"games": games, "odds": odds}


#step 2:clean + build features
@asset
def cleaned_nba_features(raw_nba_data):
    games = raw_nba_data["games"].copy()
    odds = raw_nba_data["odds"].copy()

    #sort by date
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = games.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    games = games.drop_duplicates(["game_id", "team_id"])

    games["win"] = (games["wl"] == "W").astype(int)

    #each game has 2 rows, so team pts - opp pts = 2*pts - total
    game_total = games.groupby("game_id")["pts"].transform("sum")
    games["pt_diff"] = 2 * games["pts"] - game_total

    games["roll_win_rate"] = rolling_past10(games, "win").fillna(0.5).round(3)
    games["roll_pt_diff"] = rolling_past10(games, "pt_diff").fillna(0).round(2)

    #days since last game, max 7 (first game of season counts as 7)
    days_since = games.groupby("team_id")["game_date"].diff().dt.days
    games["rest_days"] = days_since.fillna(7).clip(upper=7)
    games["b2b"] = (games["rest_days"] == 1).astype(int)

    #split into home/away and put both teams on one row
    stats = ["roll_win_rate", "roll_pt_diff", "rest_days", "b2b"]
    is_home = games["is_home"].isin([1, "1", True, "t", "T"])

    home_names = {"win": "home_win"}
    away_names = {}
    for s in stats:
        home_names[s] = "home_" + s
        away_names[s] = "away_" + s

    home = games[is_home].drop_duplicates("game_id").rename(columns=home_names)
    away = games[~is_home].drop_duplicates("game_id")
    away = away[["game_id"] + stats].rename(columns=away_names)
    home = home.merge(away, on="game_id")

    #price1 = away team, price2 = home team
    odds["away_raw"] = odds["price1"].apply(ml_to_prob)
    odds["home_raw"] = odds["price2"].apply(ml_to_prob)
    odds = odds.groupby("game_id", as_index=False).agg(
        away_raw=("away_raw", "mean"),
        home_raw=("home_raw", "mean"),
        home_ml=("price2", "median"),
    )

    #take out vig so home + away = 1
    total_prob = odds["home_raw"] + odds["away_raw"]
    odds["mkt_home_prob"] = (odds["home_raw"] / total_prob).round(4)

    feature_cols = []
    for side in ["home", "away"]:
        for s in stats:
            feature_cols.append(side + "_" + s)

    keep = ["game_id", "game_date", "season_year", "team_id", "home_win"] + feature_cols
    df = home[keep].merge(odds[["game_id", "mkt_home_prob", "home_ml"]], on="game_id")
    df = df.dropna(subset=["mkt_home_prob"])
    df["game_date"] = df["game_date"].dt.strftime("%Y-%m-%d")

    print("games after dedupe + merge:", len(df))
    return df


#step 3: save to sqlite
@asset
def nba_database(cleaned_nba_features):
    conn = sqlite3.connect("data/nba_analytics.db")
    cleaned_nba_features.to_sql("nba_game_features", conn, if_exists="replace", index=False)
    conn.close()
    return "Database updated in data/nba_analytics.db"


#dagster job = run every monday at 8am
nba_job = define_asset_job(name="nba_pipeline_job")
weekly_schedule = ScheduleDefinition(job=nba_job, cron_schedule="0 8 * * 1")

defs = Definitions(
    assets=[raw_nba_data, cleaned_nba_features, nba_database],
    schedules=[weekly_schedule],
)