import sys
import os
import streamlit as st
from google.cloud import bigquery
import pandas as pd

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.predict_prob_over import predict_probability_next_game

@st.cache_data(ttl=3600)
def load_player_names():
    client = bigquery.Client(project="nba-prop-predictions")
    df = client.query("""
        SELECT DISTINCT player_name
        FROM `nba-prop-predictions.nba_props.player_game_logs`
        WHERE season = '2025-26'
        ORDER BY player_name
    """).to_dataframe(create_bqstorage_client=False)
    return df["player_name"].tolist()

st.set_page_config(page_title="NBA Prop Explorer", layout="centered")

st.title("🏀 NBA Prop Explorer (PTS)")
st.caption("Estimate player prop over/under probabilities using machine learning.")

TEAM_ABBRS = [
    "ATL","BOS","BKN","CHA","CHI","CLE","DAL","DEN","DET","GSW",
    "HOU","IND","LAC","LAL","MEM","MIA","MIL","MIN","NOP","NYK",
    "OKC","ORL","PHI","PHX","POR","SAC","SAS","TOR","UTA","WAS"
]

with st.sidebar:
    st.header("Inputs")

    player_names = load_player_names()

    default_player = "Austin Reaves"
    default_index = player_names.index(default_player) if default_player in player_names else 0

    player_name = st.selectbox("Player", player_names, index=default_index)
    line = st.number_input("Points line", value=25.5, step=0.5)

    opp = st.selectbox("Opponent", TEAM_ABBRS, index=TEAM_ABBRS.index("DAL"))
    is_home = st.toggle("Home game?", value=True)

    run = st.button("Run prediction", type="primary")

if run:
    try:
        result = predict_probability_next_game(player_name, float(line), opp, is_home)

        st.subheader(f"{result['player']}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted PTS", f"{result['predicted_points']:.2f}")
        c2.metric("P(Over)", f"{result['p_over']:.3f}")
        c3.metric("Recommendation", result["recommendation"])

        with st.expander("Details", expanded=True):
            st.write(f"**Line:** {result['line']}")
            st.write(f"**P(Under):** {result['p_under']:.3f}")
            st.write(f"**Raw prediction:** {result['raw_predicted_points']:.2f}")
            st.write(f"**Cap:** {result['cap']:.2f}")
            st.write(f"**Opponent:** {result['opponent']}")
            st.write(f"Team pts (last 5): {result['team_pts_for_5']:.1f}")
            st.write(f"Opp pts allowed (last 5): {result['opp_pts_allowed_5']:.1f}")
            st.write(f"**Team pts (last 10):** {result['team_pts_for_10']}")
            st.write(f"**Opp pts allowed (last 10):** {result['opp_pts_allowed_10']}")

    except Exception as e:
        st.error(f"Error: {e}")
        st.info("If this is a BigQuery auth issue, make sure GOOGLE_APPLICATION_CREDENTIALS is set in your terminal.")