# Airline operations in SQL

How often does a flight arrive on time, and which routes would an operations team look at first? I built a flight-level warehouse from six months of U.S. Bureau of Transportation Statistics records so I could answer those questions and test whether schedule and historical data could help predict a late departure.

[Explore the dashboard](https://battina1999.github.io/airline-data-platform/) · [Browse the dbt models and lineage](https://battina1999.github.io/airline-data-platform/lineage/) · [Read the model evaluation](docs/model_card.md)

## A question you can check in SQL

Among routes with at least 2,000 scheduled flights in the extract, **San Diego to San Francisco had the lowest on-time rate, 54.48%**. Of 2,987 scheduled flights on that route, 32 were cancelled. I keep cancellations beside the on-time rate because the two measures use different denominators. Here, a diversion counts as a flown flight and cannot count as an on-time arrival.

Run this query in DuckDB from the repository root. It reads the same small Parquet file as the dashboard.

```sql
SELECT route, total_flights, cancelled_flights, on_time_pct
FROM read_parquet('dashboards/public_data/route_performance.parquet')
WHERE total_flights >= 2000
ORDER BY on_time_pct, total_flights DESC, route
LIMIT 5;
```

The sample covers **February through June 2024 and January 2025**. The six monthly source files contain 3,453,795 records. The published marts represent 3,453,792 flights across 15 carriers and 345 airports. The rankings describe those six months. [Source file counts](docs/data_profile.md) · [Published extract](dashboards/public_data) · [Route aggregation SQL](dbt/airline_dwh/models/marts/analytics/route_performance.sql)

## How a record reaches the dashboard

1. The [BTS adapter](ingestion/bts_adapter.py) reads the monthly CSVs into DuckDB and builds the airport and carrier reference tables from the feed. [Raw-data checks](quality/validate.py) record issues before transformation.
2. The [staging SQL](dbt/airline_dwh/models/staging/stg_flights.sql) keeps one row per flight ID, handles missing delays and distinguishes cancellations from diversions. The [incremental flight fact](dbt/airline_dwh/models/marts/facts/fact_flights.sql) revisits three days to pick up corrections. A [reconciliation report](quality/reconciliation.py) compares source, raw and staged row counts.
3. The [analytics models](dbt/airline_dwh/models/marts/analytics) calculate route, carrier and daily measures from the flight fact. The public dashboard reads the aggregated output. The repository also includes [Power BI measures and setup](dashboards/powerbi) and a [Streamlit version](dashboards/streamlit_app.py).

## Departure-delay prediction

I used a 15-minute departure delay as the label and compared logistic regression with LightGBM. The [feature SQL](dbt/airline_dwh/models/ml/fct_features_flight.sql) calculates each route’s and carrier’s 30-day delay history through the previous day. I trained on February–May 2024, chose the threshold on June, and kept January 2025 for testing.

Across **523,435 January flights**, LightGBM had the higher ROC AUC (0.6223 vs. 0.6156). For a team reviewing only the highest-risk tenth of flights, logistic regression did slightly better. **29.66%** of its flagged flights departed late, compared with **29.11%** for LightGBM and **18.23%** across the full test set. The [saved metrics](ml/artifacts/metrics.json) include both results. The [FastAPI demo](ml/api.py) uses saved lookups for route history and congestion. Its estimates use historical conditions.

## Run locally

From the repository root, use Python 3.10 and a virtual environment.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
make setup
make pipeline
make dashboard
```

The default run generates synthetic records so you can follow the whole pipeline on a laptop. To exercise the real-file adapter with the small BTS-format fixture included here, run the following command in the same environment.

```bash
BTS_DATA_DIR="$PWD/tests/fixtures/bts_sample" make pipeline SOURCE=bts
```

To rebuild from the six original monthly extracts, point `BTS_DATA_DIR` at the unpacked BTS CSVs instead. The [CI workflow](.github/workflows/ci.yml) exercises the fixture and synthetic paths. [Airflow DAGs](airflow/dags) are included for orchestration.
