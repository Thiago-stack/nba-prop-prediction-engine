import pandas as pd
from google.cloud import bigquery

PROJECT_ID = "nba-prop-predictions"   # change if needed
DATASET = "nba_props"
TABLE = "player_game_logs"
SEASON = "2025-26"

def load_data() -> pd.DataFrame:
    client = bigquery.Client(project=PROJECT_ID)

    query = f"""
        SELECT *
        FROM `{PROJECT_ID}.{DATASET}.{TABLE}`
        WHERE season = '{SEASON}'
        ORDER BY player_id, game_date
    """
    return client.query(query).to_dataframe(create_bqstorage_client=False)

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["player_id", "game_date"]).copy()

    g = df.groupby("player_id", group_keys=False)

    # Rolling player form (shift(1) prevents leakage)
    df["pts_mean_5"]  = g["pts"].apply(lambda s: s.shift(1).rolling(5).mean())
    df["pts_mean_10"] = g["pts"].apply(lambda s: s.shift(1).rolling(10).mean())
    df["pts_std_10"]  = g["pts"].apply(lambda s: s.shift(1).rolling(10).std())

    # Rolling minutes (role proxy)
    df["min_mean_5"]  = g["minutes"].apply(lambda s: s.shift(1).rolling(5).mean())
    df["min_mean_10"] = g["minutes"].apply(lambda s: s.shift(1).rolling(10).mean())

    # Minutes trend: last5_mean - prev5_mean
    last5 = g["minutes"].apply(lambda s: s.shift(1).rolling(5).mean())
    prev5 = g["minutes"].apply(lambda s: s.shift(6).rolling(5).mean())
    df["min_trend_5"] = last5 - prev5

    # Rest days + back-to-back
    df["prev_game_date"] = g["game_date"].shift(1)
    df["rest_days"] = (pd.to_datetime(df["game_date"]) - pd.to_datetime(df["prev_game_date"])).dt.days
    df["b2b_flag"] = (df["rest_days"] == 1).astype(int)

    return df

if __name__ == "__main__":
    df = load_data()
    df = add_features(df)

    # Drop early games with not enough history for rolling windows
    model_df = df.dropna(subset=["pts_mean_10", "min_mean_10", "pts_std_10", "rest_days"]).copy()

    print("Rows total:", len(df))
    print("Rows after dropping NA (model-ready):", len(model_df))
    print(model_df[[
        "player_name","game_date","pts","minutes",
        "pts_mean_5","pts_mean_10","pts_std_10",
        "min_mean_5","min_mean_10","min_trend_5",
        "rest_days","b2b_flag"
    ]].head(15))
