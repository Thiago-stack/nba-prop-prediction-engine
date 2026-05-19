# NBA Prop Prediction Engine

Machine learning project for estimating NBA player prop over/under probabilities using rolling player performance, matchup context, and game environment features.

Built using Python, BigQuery, XGBoost, and Streamlit

---

## Features

- Rolling player form metrics (5 & 10 games)
- Minutes trend analysis
- Rest days and back-to-back indicators
- Team scoring environment features
- Opponent defensive matchup features
- Monte Carlo probability simulation
- Over / Under / No Bet recommendation logic
- Interactive Streamlit dashboard
- BigQuery-backed data pipeline

---

## Tech Stack

- Python
- pandas
- XGBoost
- scikit-learn
- Google BigQuery
- Streamlit
- nba_api

---

## Dashboard Preview

Dashboard screenshots coming soon

---

## Project Structure

```text
nba-prop-engine/
│
├── app/
│   └── app.py              Streamlit dashboard
│
├── src/
│   ├── features/           Feature engineering utilities
│   ├── ingest/             Data ingestion scripts
│   └── models/             Training and prediction logic
│
├── models/                 Saved trained models and artifacts
│
├── screenshots/
│
├── requirements.txt
├── README.md
├── test_bigquery.py
└── .gitignore
```

---

## Run Instructions

### 1. Create and activate virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Set Google credentials

```powershell
$env:GOOGLE_APPLICATION_CREDENTIALS="path_to_service_account.json"
```

### 4. Train model

```powershell
python src/models/train_pts_model_current_season.py
```

### 5. Launch dashboard

```powershell
streamlit run app/app.py
```

---

## Notes

This project was developed as a sports analytics and machine learning portfolio project focused on NBA player prop modeling workflows and interactive prediction tools.

This model is intended for educational and portfolio purposes only and should not be considered financial or betting advice. 

Due to the limitations of unofficial NBA APIs, live data ingestion reliability may vary.