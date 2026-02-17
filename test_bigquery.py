from google.cloud import bigquery

def test_connection():
    client = bigquery.Client()

    query = """
    SELECT 'BigQuery is working!' AS message
    """

    results = client.query(query).to_dataframe()
    print(results)

if __name__ == "__main__":
    test_connection()
