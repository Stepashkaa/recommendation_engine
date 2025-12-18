from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

import json
import joblib
import numpy as np
from sqlalchemy import text

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    log_loss,
    classification_report,
    confusion_matrix,
)

from .db import SessionLocal
from .ml_features import FEATURE_NAMES, calc_features, build_city_weight_from_history


MODEL_PATH = (Path(__file__).resolve().parent.parent / "models" / "model.joblib")
REPORT_PATH = (Path(__file__).resolve().parent.parent / "models" / "train_report.json")
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

# -------- SQL --------

SQL_TRAIN_ROWS = text("""
select
  r.id as recommendation_id,
  r.is_selected as is_selected,
  r.is_shown as is_shown,

  us.id as search_id,
  us.user_id as user_id,
  us.destination_city_id as destination_city_id,
  us.persons_count as persons_count,
  us.budget_min as budget_min,
  us.budget_max as budget_max,

  td.id as tour_departure_id,
  td.start_date,
  td.capacity_total,
  td.capacity_reserved,
  td.price_override,

  t.base_price,
  t.duration_days,
  t.base_city_id,

  min(ac.id) as arrival_city_id

from recommendations r
join user_searches us on us.id = r.user_search_id
join tour_departures td on td.id = r.tour_departure_id
join tours t on t.id = td.tour_id

left join flight_tour_departure ftd on ftd.tour_departure_id = td.id
left join flights f on f.id = ftd.flight_id
left join airports aa on aa.id = f.arrival_airport_id
left join cities ac on ac.id = aa.city_id

where r.is_shown = true

group by
  r.id, r.is_selected, r.is_shown,
  us.id, us.user_id, us.destination_city_id, us.persons_count, us.budget_min, us.budget_max,
  td.id, td.start_date, td.capacity_total, td.capacity_reserved, td.price_override,
  t.base_price, t.duration_days, t.base_city_id
""")

SQL_USER_LAST_BOOKINGS = text("""
select
  b.created_at,
  t.base_city_id as base_city_id
from bookings b
join tour_departures td on td.id = b.tour_departure_id
join tours t on t.id = td.tour_id
where b.user_id = :user_id
order by b.created_at desc
limit :limit
""")

SQL_USER_LAST_VIEWS = text("""
select
  tv.viewed_at,
  t.base_city_id as base_city_id
from tour_views tv
join tours t on t.id = tv.tour_id
where tv.user_id = :user_id
order by tv.viewed_at desc
limit :limit
""")


def _safe_int(x, default=0):
    try:
        return int(x)
    except Exception:
        return default


def main():
    db = SessionLocal()
    try:
        rows = db.execute(SQL_TRAIN_ROWS).mappings().all()
        rows = [dict(r) for r in rows]

        if len(rows) < 20:
            print(f"[train] Not enough rows for training: {len(rows)}. Need ~20+ shown recommendations.")
            return

        # ---- prepare per-user history once ----
        user_ids = sorted({int(r["user_id"]) for r in rows if r.get("user_id") is not None})
        history_by_user: Dict[int, Dict[str, Any]] = {}

        for uid in user_ids:
            bookings = db.execute(SQL_USER_LAST_BOOKINGS, {"user_id": uid, "limit": 10}).mappings().all()
            views = db.execute(SQL_USER_LAST_VIEWS, {"user_id": uid, "limit": 20}).mappings().all()
            city_weight = build_city_weight_from_history(
                bookings=[dict(b) for b in bookings],
                views=[dict(v) for v in views],
            )
            history_by_user[uid] = {"city_weight": city_weight}

        X: List[List[float]] = []
        y: List[int] = []
        groups: List[int] = []  # user_id for group split

        for r in rows:
            uid = _safe_int(r.get("user_id"))
            city_weight = history_by_user.get(uid, {}).get("city_weight", {})

            search = {
                "destination_city_id": r.get("destination_city_id"),
                "persons_count": r.get("persons_count"),
                "budget_min": r.get("budget_min"),
                "budget_max": r.get("budget_max"),
            }

            candidate = {
                "base_city_id": r.get("base_city_id"),
                "arrival_city_id": r.get("arrival_city_id"),
                "start_date": r.get("start_date"),
                "capacity_total": r.get("capacity_total"),
                "capacity_reserved": r.get("capacity_reserved"),
                "price_override": r.get("price_override"),
                "base_price": r.get("base_price"),
                "duration_days": r.get("duration_days"),
            }

            feats = calc_features(candidate, search, city_weight)
            X.append(feats)
            y.append(1 if r.get("is_selected") is True else 0)
            groups.append(uid)

        X = np.array(X, dtype=float)
        y = np.array(y, dtype=int)
        groups = np.array(groups, dtype=int)

        pos = int(y.sum())
        neg = int(len(y) - pos)
        print(f"[train] rows={len(y)} pos={pos} neg={neg} users={len(set(groups.tolist()))}")

        if pos < 5:
            print(f"[train] Too few positives(selected=1): {pos}. Make more user selections.")
            return

        # ---- Group split by user to avoid leakage ----
        # if too few users, fallback to random split by rows
        unique_users = len(set(groups.tolist()))
        if unique_users >= 5:
            splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
            train_idx, test_idx = next(splitter.split(X, y, groups=groups))
            split_type = "group_by_user"
        else:
            # fallback: use first 80/20
            n = len(y)
            cut = max(1, int(n * 0.8))
            train_idx = np.arange(0, cut)
            test_idx = np.arange(cut, n)
            split_type = "row_fallback"

        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        # ---- build pipeline ----
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                n_jobs=None,
            )),
        ])

        pipeline.fit(X_train, y_train)

        # ---- metrics on test ----
        proba_test = pipeline.predict_proba(X_test)[:, 1]
        pred_test = (proba_test >= 0.5).astype(int)

        # Some metrics require both classes present in test
        metrics: Dict[str, Any] = {}
        metrics["split_type"] = split_type
        metrics["train_rows"] = int(len(y_train))
        metrics["test_rows"] = int(len(y_test))
        metrics["train_pos"] = int(y_train.sum())
        metrics["test_pos"] = int(y_test.sum())

        # log loss works if proba in (0..1)
        try:
            metrics["logloss"] = float(log_loss(y_test, proba_test, labels=[0, 1]))
        except Exception as e:
            metrics["logloss"] = None
            print(f"[train] logloss error: {e}")

        # ROC-AUC + PR-AUC require both classes in y_test
        if len(np.unique(y_test)) == 2:
            metrics["roc_auc"] = float(roc_auc_score(y_test, proba_test))
            metrics["pr_auc"] = float(average_precision_score(y_test, proba_test))
        else:
            metrics["roc_auc"] = None
            metrics["pr_auc"] = None
            print("[train] Warning: y_test has only one class -> ROC-AUC/PR-AUC undefined. Add more data/users.")

        cm = confusion_matrix(y_test, pred_test, labels=[0, 1])
        metrics["confusion_matrix"] = {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        }

        report = classification_report(y_test, pred_test, digits=4, output_dict=True, zero_division=0)
        metrics["classification_report"] = report

        # ---- print summary ----
        print(f"[train] split={split_type} train={len(y_train)} test={len(y_test)}")
        if metrics["roc_auc"] is not None:
            print(f"[train] ROC-AUC={metrics['roc_auc']:.4f}  PR-AUC={metrics['pr_auc']:.4f}  logloss={metrics['logloss']:.4f}")
        else:
            print(f"[train] logloss={metrics['logloss'] if metrics['logloss'] is not None else '—'}")

        print("[train] confusion_matrix (tn fp / fn tp):")
        print(f"        {cm[0,0]} {cm[0,1]}")
        print(f"        {cm[1,0]} {cm[1,1]}")
        print("[train] classification_report (threshold=0.5):")
        # pretty print minimal
        print(f"        precision_1={report['1']['precision']:.4f} recall_1={report['1']['recall']:.4f} f1_1={report['1']['f1-score']:.4f}")

        # ---- save model bundle ----
        bundle = {
            "pipeline": pipeline,
            "feature_names": FEATURE_NAMES,
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "rows": int(len(y)),
            "metrics": metrics,
        }

        joblib.dump(bundle, MODEL_PATH)
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

        print(f"[train] saved -> {MODEL_PATH}")
        print(f"[train] report -> {REPORT_PATH}")

    finally:
        db.close()


if __name__ == "__main__":
    main()
