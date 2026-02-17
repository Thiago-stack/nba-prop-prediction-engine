import pandas as pd
from nba_api.stats.endpoints import leaguegamelog
from google.cloud import bigquery

PROJECT_ID = "nba-prop-predictions"
DATASET = "nba_props"
TABLE = "player_game_logs"

def fetch_league_player_gamelog(season: str) -> pd.DataFrame:
    """
    Pulls all NBA player game logs for a season from nba_api.
    season format: "2025-26"
    """
    resp = leaguegamelog.LeagueGameLog(
        season=season,
        season_type_all_star="Regular Season",
        player_or_team_abbreviation="P"
    )
    df = resp.get_data_frames()[0].copy()

    # Basic cleanup / normalize
    df["game_date"] = pd.to_datetime(df["GAME_DATE"]).dt.date
    df["season"] = season
    df["player_id"] = df["PLAYER_ID"].astype("int64")
    df["player_name"] = df["PLAYER_NAME"].astype(str)
    df["team_id"] = df["TEAM_ID"].astype("int64")
    df["team_abbr"] = df["TEAM_ABBREVIATION"].astype(str)
    df["game_id"] = df["GAME_ID"].astype(str)

    # Matchup parsing: "LAL vs BOS" or "LAL @ BOS"
    matchup = df["MATCHUP"].astype(str)
    df["is_home"] = matchup.str.contains("vs")
    df["opp_team_abbr"] = matchup.str.split().str[-1]

    # minutes: nba_api sometimes gives MIN as string/float
    df["minutes"] = pd.to_numeric(df["MIN"], errors="coerce")

    # stats
    df["pts"] = df["PTS"].astype("int64")
    df["reb"] = df["REB"].astype("int64")
    df["ast"] = df["AST"].astype("int64")
    df["fg3m"] = df["FG3M"].astype("int64")

    keep = [
        "game_id", "game_date", "season",
        "player_id", "player_name",
        "team_id", "team_abbr",
        "opp_team_abbr", "is_home",
        "minutes", "pts", "reb", "ast", "fg3m"
    ]
    return df[keep]

def load_to_bigquery(df: pd.DataFrame) -> None:
    client = bigquery.Client(project=PROJECT_ID)
    table_id = f"{PROJECT_ID}.{DATASET}.{TABLE}"

    job_config = bigquery.LoadJobConfig(
        write_disposition="WRITE_APPEND",
        schema_update_options=[bigquery.SchemaUpdateOption.ALLOW_FIELD_ADDITION],
    )

    # Deduplicate to avoid double loads
    df = df.drop_duplicates(subset=["game_id", "player_id"])

    load_job = client.load_table_from_dataframe(df, table_id, job_config=job_config)
    load_job.result()
    print(f"Loaded {len(df):,} rows into {table_id}")

if __name__ == "__main__":
    # Start small: current season only. Change as needed.
    season = "2025-26"
    df = fetch_league_player_gamelog(season)
    print(df.head())
    load_to_bigquery(df)
