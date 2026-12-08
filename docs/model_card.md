# Predicting a late departure

A flight is delayed here if it departs at least 15 minutes late. I compared logistic regression with LightGBM to see which would better identify flights worth a second look for an operations team.

## Evaluation

I trained on February through May 2024 and used June to select the threshold with the highest F1 score. January 2025 was held out until evaluation. The source has a six-month gap after June, so January starts with little recent route or carrier history. Flights need a recorded departure delay and must be uncancelled to enter the evaluation.

| Period | Flights evaluated | Departed late |
| --- | ---: | ---: |
| June 2024 (validation) | 603,256 | 25.31% |
| January 2025 (test) | 523,435 | 18.23% |

| January test metric | Logistic regression | LightGBM |
| --- | ---: | ---: |
| ROC AUC | 0.6156 | 0.6223 |
| Average precision | 0.2553 | 0.2519 |
| Brier score | 0.1492 | 0.1461 |
| Threshold selected on June | 0.2695 | 0.2444 |
| Precision at that threshold | 25.83% | 25.33% |
| Recall at that threshold | 41.03% | 45.33% |
| Precision in highest-risk tenth | 29.66% | 29.11% |
| Lift in highest-risk tenth | 1.63× | 1.60× |

A team that can review only one flight in ten should look at the last two rows. Precision there measures how many flights in the review queue actually departed late. Lift compares that share with the delay rate for all eligible flights in January. [Metrics and feature names](../ml/artifacts/metrics.json) · [Training and evaluation code](../ml/train.py)

## What goes into a prediction

The [feature SQL](../dbt/airline_dwh/models/ml/fct_features_flight.sql) combines schedule attributes with earlier delay rates. Route and carrier history use the previous 30 calendar days and stop the day before departure. The hourly congestion feature counts flights at the origin in the labelled sample. Cancellations and flights without a recorded departure delay are already filtered out at that stage, so it only approximates the number of scheduled flights known in advance. Weather is outside the model.

The [batch scoring DAG](../airflow/dags/score_flights_dag.py) scores the most recent day in the feature table. The [API](../ml/api.py) uses saved route and carrier lookups and historical median congestion for the airport and hour. Requesting a different date changes the calendar features, while those saved lookups stay fixed. An unknown route uses fallback distance and history values. An unknown carrier returns a validation error.

These results measure retrospective ranking on the January feature table. A forward-looking deployment would need the schedule as it was known before departure, features calculated as of the prediction time, and a fresh evaluation on those inputs.

_Last trained 2026-07-11T02:19Z._
