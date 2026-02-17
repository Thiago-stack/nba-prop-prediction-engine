import numpy as np
import pandas as pd
import joblib
from google.cloud import bigquery

PROJECT_ID = "nba-prop-predictions"
DATASET = "nba_props"
TABLE = "player_game_logs"
SEASON = "2025-26"

MODEL_PATH = "models"

def load_latest_player_row(player_name: str):
    client = bigquery.Client(project=PROJECT_ID)

    query = f"""
    SELECT
        p.*,
        t.team_pts_for_5,
        t.team_pts_for_10,
        t.opp_pts_allowed_5,
        t.opp_pts_allowed_10
    FROM `{PROJECT_ID}.{DATASET}.{TABLE}` p
    LEFT JOIN `{PROJECT_ID}.{DATASET}.team_game_features` t
        ON p.game_id = t.game_id
        AND p.team_abbr = t.team_abbr
    WHERE p.season = '{SEASON}'
        AND p.player_name = '{player_name}'
    ORDER BY p.game_date DESC
    LIMIT 15
    """


    df = client.query(query).to_dataframe(create_bqstorage_client=False)
    return df.sort_values("game_date")

def build_single_row_features(df: pd.DataFrame):
    df = df.sort_values("game_date").copy()

    # Rolling points (shifted)
    df["pts_mean_5"] = df["pts"].shift(1).rolling(5).mean()
    df["pts_mean_10"] = df["pts"].shift(1).rolling(10).mean()
    df["pts_std_10"] = df["pts"].shift(1).rolling(10).std()

    # Rolling minutes (shifted)
    df["min_mean_5"] = df["minutes"].shift(1).rolling(5).mean()
    df["min_mean_10"] = df["minutes"].shift(1).rolling(10).mean()

    # Minutes trend
    last5 = df["minutes"].shift(1).rolling(5).mean()
    prev5 = df["minutes"].shift(6).rolling(5).mean()
    df["min_trend_5"] = last5 - prev5

    # Rest / B2B
    df["prev_game_date"] = df["game_date"].shift(1)
    df["rest_days"] = (pd.to_datetime(df["game_date"]) - pd.to_datetime(df["prev_game_date"])).dt.days
    df["b2b_flag"] = (df["rest_days"] == 1).astype(int)

    # Readiness proxies (NEW)
    df["mins_last1"] = df["minutes"].shift(1)
    df["pts_last1"] = df["pts"].shift(1)
    df["games_last10"] = df["minutes"].shift(1).rolling(10).count()

    df["min_drop_flag"] = (df["mins_last1"] < (df["min_mean_10"] - 8)).astype(int)

    return df.iloc[-1]  # latest row


def predict_probability(player_name: str, line: float):
    model = joblib.load(f"{MODEL_PATH}/xgb_pts_model.joblib")
    residuals = np.load(f"{MODEL_PATH}/train_residuals.npy")
    features = joblib.load(f"{MODEL_PATH}/features_list.joblib")

    df = load_latest_player_row(player_name)
    row = build_single_row_features(df)

    missing = [c for c in features if c not in row.index]
    if missing:
        raise ValueError(f"Missing features in prediction row: {missing}")


    X = row[features].values.reshape(1, -1).astype(float)
    pred_mean = model.predict(X)[0]

    # Monte Carlo via residuals
    simulated = pred_mean + residuals
    p_over = np.mean(simulated > line)

    print(f"\nPlayer: {player_name}")
    print()
    print(f"Predicted Points: {pred_mean:.2f}")
    print(f"Line: {line}")
    print(f"P(Over): {p_over:.3f}")
    print(f"P(Under): {1 - p_over:.3f}")
    if p_over >= 0.57:
        rec = "OVER"
    elif p_over <= 0.43:
        rec = "UNDER"
    else:
        rec = "NO BET"
    print("Recommendation:", rec)
    print()
    print("Opponent:", row["opp_team_abbr"])
    print("Team pts for 10:", row["team_pts_for_10"])
    print("Opp pts allowed 10:", row["opp_pts_allowed_10"])

if __name__ == "__main__":
    predict_probability("Austin Reaves", 25.5)
