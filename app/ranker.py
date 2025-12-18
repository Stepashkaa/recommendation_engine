from typing import Dict, Any
from datetime import date

def _similarity(x: float, center: float) -> float:
    denom = max(1.0, abs(center))
    diff = abs(x - center) / denom
    return 1.0 / (1.0 + diff)

def _soon_score(days_to_start: int) -> float:
    return 1.0 / (1.0 + max(0, days_to_start) / 7.0)

def matches_filters(c: Dict[str, Any], s: Dict[str, Any]) -> bool:
    # ✅ destination city: сравниваем с arrival_city_id (а не base_city)
    if s.get("destination_city_id") is not None:
        if c.get("arrival_city_id") is None:
            return False
        if int(c["arrival_city_id"]) != int(s["destination_city_id"]):
            return False

    # даты: start_date должен попасть в диапазон
    if s.get("date_from") is not None and c["start_date"] < s["date_from"]:
        return False
    if s.get("date_to") is not None and c["start_date"] > s["date_to"]:
        return False

    persons = int(s.get("persons_count") or 1)
    avail = int(c.get("capacity_total") or 0) - int(c.get("capacity_reserved") or 0)
    if avail < persons:
        return False

    # бюджет: общий (price_per_person * persons)
    price_pp = c["price_override"] if c.get("price_override") is not None else c.get("base_price")
    if price_pp is None:
        return False
    total = float(price_pp) * persons

    if s.get("budget_min") is not None and total < float(s["budget_min"]):
        return False
    if s.get("budget_max") is not None and total > float(s["budget_max"]):
        return False

    return True

def score_candidate(c: Dict[str, Any],
                    s: Dict[str, Any],
                    city_weight: Dict[int, float]) -> float:

    # предпочтение по base_city (как "город вылета/витрина") — можно оставить
    cand_city = int(c["base_city_id"])
    max_w = max(city_weight.values()) if city_weight else 1.0
    city_score = (city_weight.get(cand_city, 0.0) / max_w) if max_w > 0 else 0.0

    budget_score = 0.5
    if s.get("budget_max") is not None:
        persons = int(s.get("persons_count") or 1)
        price_pp = float(c["price_override"]) if c.get("price_override") is not None else float(c["base_price"])
        total = price_pp * persons
        budget_score = _similarity(total, float(s["budget_max"]))

    days_to_start = (c["start_date"] - date.today()).days
    soon = _soon_score(days_to_start)
    base = 0.3 + 0.7 * soon

    total = 0.50 * city_score + 0.20 * budget_score + 0.20 * soon + 0.10 * base
    return float(round(total, 4))
