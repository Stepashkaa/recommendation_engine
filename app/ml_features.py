from __future__ import annotations

from datetime import date
from typing import Dict, Any, List, Tuple
import math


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


def build_city_weight_from_history(bookings: List[Dict[str, Any]],
                                   views: List[Dict[str, Any]],
                                   booking_w: float = 1.0,
                                   view_w: float = 0.35) -> Dict[int, float]:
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


def calc_features(candidate: Dict[str, Any],
                  search: Dict[str, Any],
                  city_weight: Dict[int, float]) -> List[float]:
    """
    candidate должен содержать:
      base_city_id, arrival_city_id, start_date, capacity_total, capacity_reserved,
      price_override, base_price, duration_days
    search должен содержать:
      destination_city_id, persons_count, budget_min, budget_max, date_from/date_to (не обязательно)
    """

    persons = _safe_int(search.get("persons_count"), 1)
    persons = max(1, persons)

    base_city_id = candidate.get("base_city_id")
    city_pref_score = normalize_city_pref(city_weight, base_city_id)

    dest_id = search.get("destination_city_id")
    arrival_id = candidate.get("arrival_city_id")
    same_destination = 0
    if dest_id is not None and arrival_id is not None and int(dest_id) == int(arrival_id):
        same_destination = 1

    # days_to_start
    sd = candidate.get("start_date")
    days_to_start = 10**9
    try:
        if sd is not None:
            days_to_start = (sd - date.today()).days
    except Exception:
        pass

    duration_days = _safe_int(candidate.get("duration_days"), 0)

    price_pp = candidate.get("price_override") if candidate.get("price_override") is not None else candidate.get("base_price")
    price_per_person = _safe_float(price_pp, default=math.nan)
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
