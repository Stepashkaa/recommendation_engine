from __future__ import annotations

from datetime import datetime, date
from pathlib import Path
from typing import Dict, Any, List, Tuple
import math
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

# =========================
# Paths
# =========================
MODEL_PATH = (Path(__file__).resolve().parent.parent / "models" / "model.joblib")
REPORT_PATH = (Path(__file__).resolve().parent.parent / "models" / "train_report.json")
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

# =========================
# Feature names (same as in your ml_features.py)
# =========================
FEATURE_NAMES = [
    "city_pref_score",          # 0..1
    "same_destination",         # 0/1
    "days_to_start",            # int
    "duration_days",            # int
    "price_per_person",         # float
    "total_price",              # float
    "free_seats",               # int
    "within_budget_min",        # 0/1
    "within_budget_max",        # 0/1
    "budget_gap_to_max_norm",   # float (0..inf) (0 is best)
]

# =========================
# SQL (NO LEAKAGE)
# =========================
SQL_TRAIN_ROWS = text("""
select
  r.id as recommendation_id,
  r.is_selected as is_selected,
  r.is_shown as is_shown,

  -- event timestamp for the recommendation row:
  -- IMPORTANT: r.created_at should exist. fallback to us.created_at if needed.
  coalesce(r.created_at, us.created_at) as event_ts,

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
  r.id, r.is_selected, r.is_shown, event_ts,
  us.id, us.user_id, us.destination_city_id, us.persons_count, us.budget_min, us.budget_max,
  td.id, td.start_date, td.capacity_total, td.capacity_reserved, td.price_override,
  t.base_price, t.duration_days, t.base_city_id
""")

# history BEFORE event_ts (no leakage)
SQL_USER_LAST_BOOKINGS_BEFORE = text("""
select
  b.created_at,
  t.base_city_id as base_city_id
from bookings b
join tour_departures td on td.id = b.tour_departure_id
join tours t on t.id = td.tour_id
where b.user_id = :user_id
  and b.created_at < :before_ts
order by b.created_at desc
limit :limit
""")

SQL_USER_LAST_VIEWS_BEFORE = text("""
select
  tv.viewed_at,
  t.base_city_id as base_city_id
from tour_views tv
join tours t on t.id = tv.tour_id
where tv.user_id = :user_id
  and tv.viewed_at < :before_ts
order by tv.viewed_at desc
limit :limit
""")

# =========================
# Helpers
# =========================
def _safe_int(x, default=0) -> int:
    try:
        if x is None:
            return default
        return int(x)
    except Exception:
        return default

def _safe_float(x, default=math.nan) -> float:
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default

def build_city_weight_from_history(
    bookings: List[Dict[str, Any]],
    views: List[Dict[str, Any]],
    booking_w: float = 1.0,
    view_w: float = 0.35,
) -> Dict[int, float]:
    w: Dict[int, float] = {}
    for b in bookings or []:
        cid = b.get("base_city_id")
        if cid is None:
            continue
        cid = int(cid)
        w[cid] = w.get(cid, 0.0) + booking_w
    for v in views or []:
        cid = v.get("base_city_id")
        if cid is None:
            continue
        cid = int(cid)
        w[cid] = w.get(cid, 0.0) + view_w
    return w

def normalize_city_pref(city_weight: Dict[int, float], base_city_id: int | None) -> float:
    if not city_weight or base_city_id is None:
        return 0.0
    max_w = max(city_weight.values()) if city_weight else 1.0
    if max_w <= 0:
        return 0.0
    return float(city_weight.get(int(base_city_id), 0.0) / max_w)

def calc_features_no_leak(
    candidate: Dict[str, Any],
    search: Dict[str, Any],
    city_weight: Dict[int, float],
    ref_date: date,  # <-- key change: reference date from event_ts
) -> List[float]:
    persons = max(1, _safe_int(search.get("persons_count"), 1))

    base_city_id = candidate.get("base_city_id")
    city_pref_score = normalize_city_pref(city_weight, base_city_id)

    dest_id = search.get("destination_city_id")
    arrival_id = candidate.get("arrival_city_id")
    same_destination = 0
    if dest_id is not None and arrival_id is not None:
        try:
            same_destination = 1 if int(dest_id) == int(arrival_id) else 0
        except Exception:
            same_destination = 0

    # days_to_start relative to event time, NOT today()
    sd = candidate.get("start_date")
    days_to_start = 10**9
    try:
        if sd is not None:
            days_to_start = (sd - ref_date).days
    except Exception:
        pass

    duration_days = _safe_int(candidate.get("duration_days"), 0)

    price_pp_raw = candidate.get("price_override") if candidate.get("price_override") is not None else candidate.get("base_price")
    price_per_person = _safe_float(price_pp_raw, default=math.nan)
    total_price = price_per_person * persons if not math.isnan(price_per_person) else math.nan

    cap_total = _safe_int(candidate.get("capacity_total"), 0)
    cap_res = _safe_int(candidate.get("capacity_reserved"), 0)
    free_seats = max(0, cap_total - cap_res)

    bmin = search.get("budget_min")
    bmax = search.get("budget_max")

    within_budget_min = 1
    within_budget_max = 1
    if bmin is not None and not math.isnan(total_price):
        within_budget_min = 1 if total_price >= float(bmin) else 0
    if bmax is not None and not math.isnan(total_price):
        within_budget_max = 1 if total_price <= float(bmax) else 0

    budget_gap_to_max_norm = 0.0
    if bmax is not None and not math.isnan(total_price):
        denom = max(1.0, abs(float(bmax)))
        budget_gap_to_max_norm = abs(total_price - float(bmax)) / denom

    return [
        float(city_pref_score),
        float(same_destination),
        float(days_to_start),
        float(duration_days),
        float(price_per_person if not math.isnan(price_per_person) else 0.0),
        float(total_price if not math.isnan(total_price) else 0.0),
        float(free_seats),
        float(within_budget_min),
        float(within_budget_max),
        float(budget_gap_to_max_norm),
    ]

# cache to avoid repeating the same history queries too much
# key = (user_id, before_ts_iso) -> city_weight
_CITY_WEIGHT_CACHE: Dict[Tuple[int, str], Dict[int, float]] = {}

def get_city_weight_before(db, user_id: int, before_ts: datetime) -> Dict[int, float]:
    key = (int(user_id), before_ts.isoformat(timespec="seconds"))
    if key in _CITY_WEIGHT_CACHE:
        return _CITY_WEIGHT_CACHE[key]

    bookings = db.execute(
        SQL_USER_LAST_BOOKINGS_BEFORE,
        {"user_id": user_id, "before_ts": before_ts, "limit": 10},
    ).mappings().all()

    views = db.execute(
        SQL_USER_LAST_VIEWS_BEFORE,
        {"user_id": user_id, "before_ts": before_ts, "limit": 20},
    ).mappings().all()

    city_weight = build_city_weight_from_history(
        bookings=[dict(b) for b in bookings],
        views=[dict(v) for v in views],
    )

    _CITY_WEIGHT_CACHE[key] = city_weight
    return city_weight

# =========================
# Main
# =========================
def main():
    db = SessionLocal()
    try:
        rows = db.execute(SQL_TRAIN_ROWS).mappings().all()
        rows = [dict(r) for r in rows]

        if len(rows) < 20:
            print(f"[train] Not enough rows for training: {len(rows)}. Need ~20+ shown recommendations.")
            return

        # validate event_ts
        bad_ts = [r for r in rows if r.get("event_ts") is None]
        if bad_ts:
            print("[train] ERROR: Some rows have event_ts = NULL. Add created_at to recommendations/user_searches.")
            print(f"[train] rows_with_null_event_ts={len(bad_ts)}")
            return

        X: List[List[float]] = []
        y: List[int] = []
        groups: List[int] = []  # user_id

        for r in rows:
            uid = _safe_int(r.get("user_id"))
            event_ts = r.get("event_ts")  # datetime
            if uid <= 0 or event_ts is None:
                continue

            # build search & candidate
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

            # NO LEAK: history strictly before event_ts
            city_weight = get_city_weight_before(db, uid, event_ts)

            feats = calc_features_no_leak(
                candidate=candidate,
                search=search,
                city_weight=city_weight,
                ref_date=event_ts.date(),
            )

            X.append(feats)
            y.append(1 if r.get("is_selected") is True else 0)
            groups.append(uid)

        if len(y) < 20:
            print(f"[train] Not enough usable rows after filtering: {len(y)}")
            return

        X = np.array(X, dtype=float)
        y = np.array(y, dtype=int)
        groups = np.array(groups, dtype=int)

        pos = int(y.sum())
        neg = int(len(y) - pos)
        uniq_users = len(set(groups.tolist()))
        print(f"[train] rows={len(y)} pos={pos} neg={neg} users={uniq_users}")

        if pos < 5:
            print(f"[train] Too few positives(selected=1): {pos}. Make more user selections.")
            return

        # group split
        if uniq_users >= 5:
            splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
            train_idx, test_idx = next(splitter.split(X, y, groups=groups))
            split_type = "group_by_user"
        else:
            # safer fallback: shuffled split by rows (still not perfect, but better than "first 80/20")
            rng = np.random.default_rng(42)
            idx = np.arange(len(y))
            rng.shuffle(idx)
            cut = max(1, int(len(y) * 0.8))
            train_idx = idx[:cut]
            test_idx = idx[cut:]
            split_type = "row_fallback_shuffled"

        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                n_jobs=None,
            )),
        ])

        pipeline.fit(X_train, y_train)

        proba_test = pipeline.predict_proba(X_test)[:, 1]
        pred_test = (proba_test >= 0.5).astype(int)

        metrics: Dict[str, Any] = {
            "split_type": split_type,
            "train_rows": int(len(y_train)),
            "test_rows": int(len(y_test)),
            "train_pos": int(y_train.sum()),
            "test_pos": int(y_test.sum()),
        }

        try:
            metrics["logloss"] = float(log_loss(y_test, proba_test, labels=[0, 1]))
        except Exception as e:
            metrics["logloss"] = None
            print(f"[train] logloss error: {e}")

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

        print(f"[train] split={split_type} train={len(y_train)} test={len(y_test)}")
        if metrics["roc_auc"] is not None:
            print(f"[train] ROC-AUC={metrics['roc_auc']:.4f}  PR-AUC={metrics['pr_auc']:.4f}  logloss={metrics['logloss']:.4f}")
        else:
            print(f"[train] logloss={metrics['logloss'] if metrics['logloss'] is not None else '—'}")

        print("[train] confusion_matrix (tn fp / fn tp):")
        print(f"        {cm[0,0]} {cm[0,1]}")
        print(f"        {cm[1,0]} {cm[1,1]}")
        print("[train] classification_report (threshold=0.5):")
        if "1" in report:
            print(f"        precision_1={report['1']['precision']:.4f} recall_1={report['1']['recall']:.4f} f1_1={report['1']['f1-score']:.4f}")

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
