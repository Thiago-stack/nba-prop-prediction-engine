import pandas as pd
from google.cloud import bigquery

PROJECT_ID = "nba-prop-predictions"
DATASET = "nba_props"
TABLE = "player_game_logs"

def load_data():
    client = bigquery.Client(project=PROJECT_ID)

    query = f"""
        SELECT *
        FROM `{PROJECT_ID}.{DATASET}.{TABLE}`
        ORDER BY player_id, game_date
    """

    df = client.query(query).to_dataframe(create_bqstorage_client=False)
    return df

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["player_id", "game_date"])

    # Rolling stats (shifted to prevent leakage)
    df["pts_mean_5"] = (
        df.groupby("player_id")["pts"]
        .shift(1)
        .rolling(5)
        .mean()
    )

    df["pts_mean_10"] = (
        df.groupby("player_id")["pts"]
        .shift(1)
        .rolling(10)
        .mean()
    )

    df["min_mean_5"] = (
        df.groupby("player_id")["minutes"]
        .shift(1)
        .rolling(5)
        .mean()
    )

    # Rest days
    df["prev_game_date"] = df.groupby("player_id")["game_date"].shift(1)
    df["rest_days"] = (
        pd.to_datetime(df["game_date"]) - pd.to_datetime(df["prev_game_date"])
    ).dt.days

    df["b2b_flag"] = (df["rest_days"] == 1).astype(int)

    return df

if __name__ == "__main__":
    df = load_data()
    df = build_features(df)

    print(df[[
        "player_name",
        "game_date",
        "pts",
        "pts_mean_5",
        "min_mean_5",
        "rest_days",
        "b2b_flag"
    ]].head(20))
