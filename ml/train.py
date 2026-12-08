"""
Flight departure-delay model training (label: dep_delay >= 15 min).

Honest-workflow rules baked in:
  * Split BY DATE, never randomly: random splits leak same-day/same-route
    information between train and test and flatter every metric.
      train      = 2024-02-01 .. 2024-05-31
      validation = 2024-06-01 .. 2024-06-30   (early stopping / threshold)
      test       = 2025-01-01 .. 2025-01-31   (6 months later — measures
                    temporal generalization across an unseen gap)
  * Baseline FIRST (logistic regression, 5 features) and reported forever.
  * `month` is excluded from model inputs: the test month (January) is outside
    the training months, so it would force extrapolation on an unseen category.

Stages (kept separate so each run is fast and inspectable):
    python ml/train.py --model baseline
    python ml/train.py --model lgbm        # + writes model card & artifacts

Artifacts -> ml/artifacts/ (models, metrics.json, serving lookups)
Plots     -> docs/img/ml_feature_importance.png
Card      -> docs/model_card.md
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import settings

ART = Path(__file__).resolve().parent / "artifacts"
IMG = Path(__file__).resolve().parents[1] / "docs" / "img"
CARD = Path(__file__).resolve().parents[1] / "docs" / "model_card.md"

SPLITS = {
    "train": ("2024-02-01", "2024-05-31"),
    "val":   ("2024-06-01", "2024-06-30"),
    "test":  ("2025-01-01", "2025-01-31"),
}

BASELINE_FEATURES = ["dep_hour", "route_delay_rate_30d", "carrier_delay_rate_30d",
                     "scheduled_departures_hour", "distance_miles"]
NUMERIC_FEATURES = BASELINE_FEATURES + ["route_flights_30d", "day_of_week"]
CATEGORICAL_FEATURES = ["distance_bucket", "carrier_type", "is_weekend"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LABEL = "is_delayed_dep"


def load_frame() -> pd.DataFrame:
    con = duckdb.connect(str(settings.duckdb_path), read_only=True)
    try:
        df = con.sql(f"""
            select flight_date, {LABEL}, {', '.join(ALL_FEATURES)}
            from main.fct_features_flight
        """).df()
    finally:
        con.close()
    df["flight_date"] = pd.to_datetime(df["flight_date"])
    for c in CATEGORICAL_FEATURES:
        df[c] = df[c].astype("category")
    df[LABEL] = df[LABEL].astype(int)
    return df


def split(df: pd.DataFrame):
    out = {}
    for name, (a, b) in SPLITS.items():
        m = (df["flight_date"] >= a) & (df["flight_date"] <= b)
        out[name] = df.loc[m]
    return out["train"], out["val"], out["test"]


def pick_threshold(y_val, p_val) -> float:
    """Choose the operating threshold on VALIDATION (max F1). A fixed 0.5 is
    meaningless at an ~18% base rate — probabilities rarely reach it."""
    from sklearn.metrics import precision_recall_curve

    prec, rec, thr = precision_recall_curve(y_val, p_val)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[int(np.argmax(f1))])


def evaluate(y_true, p, threshold: float) -> dict:
    yhat = (p >= threshold).astype(int)
    # ops view: how precise is the riskiest decile? (planning = ranking problem)
    k = max(1, len(p) // 10)
    top_idx = np.argsort(p)[-k:]
    y_arr = np.asarray(y_true)
    base = float(np.mean(y_arr))
    prec_top = float(np.mean(y_arr[top_idx]))
    return {
        "auc": round(float(roc_auc_score(y_true, p)), 4),
        "avg_precision": round(float(average_precision_score(y_true, p)), 4),
        "brier": round(float(brier_score_loss(y_true, p)), 4),
        "precision@t": round(float(precision_score(y_true, yhat, zero_division=0)), 4),
        "recall@t": round(float(recall_score(y_true, yhat, zero_division=0)), 4),
        "threshold": round(threshold, 4),
        "precision@top10pct": round(prec_top, 4),
        "lift@top10pct": round(prec_top / max(base, 1e-9), 2),
        "base_rate": round(base, 4),
        "n": int(len(y_true)),
    }


def _update_metrics(key: str, payload: dict) -> dict:
    ART.mkdir(parents=True, exist_ok=True)
    path = ART / "metrics.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = payload
    data["updated_at"] = datetime.utcnow().isoformat()
    path.write_text(json.dumps(data, indent=2))
    return data


def train_baseline(df) -> None:
    train, val, test = split(df)
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=1000, n_jobs=-1))])
    pipe.fit(train[BASELINE_FEATURES], train[LABEL])
    p_val = pipe.predict_proba(val[BASELINE_FEATURES])[:, 1]
    thr = pick_threshold(val[LABEL], p_val)
    res = {"val": evaluate(val[LABEL], p_val, thr),
           "test": evaluate(test[LABEL], pipe.predict_proba(test[BASELINE_FEATURES])[:, 1], thr)}
    res["features"] = BASELINE_FEATURES
    joblib.dump(pipe, ART / "baseline_logreg.joblib")
    _update_metrics("baseline_logreg", res)
    print("baseline:", json.dumps(res["test"], indent=2))


def train_lgbm(df) -> None:
    import lightgbm as lgb

    train, val, test = split(df)
    clf = lgb.LGBMClassifier(
        n_estimators=600, learning_rate=0.08, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8, n_jobs=4, random_state=42,
    )
    clf.fit(train[ALL_FEATURES], train[LABEL],
            eval_set=[(val[ALL_FEATURES], val[LABEL])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(0)])
    p_val = clf.predict_proba(val[ALL_FEATURES])[:, 1]
    thr = pick_threshold(val[LABEL], p_val)
    res = {"val": evaluate(val[LABEL], p_val, thr),
           "test": evaluate(test[LABEL], clf.predict_proba(test[ALL_FEATURES])[:, 1], thr)}
    res["features"] = ALL_FEATURES
    res["best_iteration"] = int(clf.best_iteration_ or 0)
    joblib.dump(clf, ART / "lgbm_delay.joblib")
    metrics = _update_metrics("lgbm", res)
    print("lgbm:", json.dumps(res["test"], indent=2))

    _plot_importance(clf)
    _export_serving_lookups()
    _write_model_card(metrics)


def _plot_importance(clf) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    IMG.mkdir(parents=True, exist_ok=True)
    imp = pd.Series(clf.feature_importances_, index=ALL_FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.plot.barh(ax=ax, color="#2a9d8f")
    ax.set_title("LightGBM feature importance (splits)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(IMG / "ml_feature_importance.png", dpi=120)
    print(f"wrote {IMG / 'ml_feature_importance.png'}")


def _export_serving_lookups() -> None:
    """Latest rolling rates per route/carrier + congestion medians, so the API
    can build the same features the model was trained on."""
    con = duckdb.connect(str(settings.duckdb_path), read_only=True)
    try:
        con.sql("""
            select origin_airport, dest_airport,
                   arg_max(route_delay_rate_30d, flight_date) as route_delay_rate_30d,
                   arg_max(route_flights_30d, flight_date)    as route_flights_30d,
                   round(median(distance_miles), 1)           as distance_miles
            from main.fct_features_flight group by 1, 2
        """).df().to_parquet(ART / "route_lookup.parquet")
        con.sql("""
            select carrier_code, any_value(carrier_type) as carrier_type,
                   arg_max(carrier_delay_rate_30d, flight_date) as carrier_delay_rate_30d
            from main.fct_features_flight group by 1
        """).df().to_parquet(ART / "carrier_lookup.parquet")
        con.sql("""
            select origin_airport, dep_hour,
                   cast(median(scheduled_departures_hour) as integer) as scheduled_departures_hour
            from main.fct_features_flight group by 1, 2
        """).df().to_parquet(ART / "congestion_lookup.parquet")
        print("serving lookups exported")
    finally:
        con.close()


def _write_model_card(metrics: dict) -> None:
    b, g = metrics["baseline_logreg"], metrics["lgbm"]
    bt, gt = b["test"], g["test"]
    CARD.write_text(f"""# Predicting a late departure

A flight is delayed here if it departs at least 15 minutes late. I compared logistic regression with LightGBM to see which would better identify flights worth a second look for an operations team.

## Evaluation

I trained on February through May 2024 and used June to select the threshold with the highest F1 score. January 2025 was held out until evaluation. The source has a six-month gap after June, so January starts with little recent route or carrier history. Flights need a recorded departure delay and must be uncancelled to enter the evaluation.

| Period | Flights evaluated | Departed late |
| --- | ---: | ---: |
| June 2024 (validation) | {g['val']['n']:,} | {g['val']['base_rate']:.2%} |
| January 2025 (test) | {gt['n']:,} | {gt['base_rate']:.2%} |

| January test metric | Logistic regression | LightGBM |
| --- | ---: | ---: |
| ROC AUC | {bt['auc']:.4f} | {gt['auc']:.4f} |
| Average precision | {bt['avg_precision']:.4f} | {gt['avg_precision']:.4f} |
| Brier score | {bt['brier']:.4f} | {gt['brier']:.4f} |
| Threshold selected on June | {bt['threshold']:.4f} | {gt['threshold']:.4f} |
| Precision at that threshold | {bt['precision@t']:.2%} | {gt['precision@t']:.2%} |
| Recall at that threshold | {bt['recall@t']:.2%} | {gt['recall@t']:.2%} |
| Precision in highest-risk tenth | {bt['precision@top10pct']:.2%} | {gt['precision@top10pct']:.2%} |
| Lift in highest-risk tenth | {bt['lift@top10pct']:.2f}× | {gt['lift@top10pct']:.2f}× |

A team that can review only one flight in ten should look at the last two rows. Precision there measures how many flights in the review queue actually departed late. Lift compares that share with the delay rate for all eligible flights in January. [Metrics and feature names](../ml/artifacts/metrics.json) · [Training and evaluation code](../ml/train.py)

## What goes into a prediction

The [feature SQL](../dbt/airline_dwh/models/ml/fct_features_flight.sql) combines schedule attributes with earlier delay rates. Route and carrier history use the previous 30 calendar days and stop the day before departure. The hourly congestion feature counts flights at the origin in the labelled sample. Cancellations and flights without a recorded departure delay are already filtered out at that stage, so it only approximates the number of scheduled flights known in advance. Weather is outside the model.

The [batch scoring DAG](../airflow/dags/score_flights_dag.py) scores the most recent day in the feature table. The [API](../ml/api.py) uses saved route and carrier lookups and historical median congestion for the airport and hour. Requesting a different date changes the calendar features, while those saved lookups stay fixed. An unknown route uses fallback distance and history values. An unknown carrier returns a validation error.

These results measure retrospective ranking on the January feature table. A forward-looking deployment would need the schedule as it was known before departure, features calculated as of the prediction time, and a fresh evaluation on those inputs.

_Last trained {metrics['updated_at'][:16]}Z._
""")
    print(f"wrote {CARD}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["baseline", "lgbm"], required=True)
    args = ap.parse_args()
    ART.mkdir(parents=True, exist_ok=True)
    frame = load_frame()
    print(f"loaded {len(frame):,} rows")
    train_baseline(frame) if args.model == "baseline" else train_lgbm(frame)
