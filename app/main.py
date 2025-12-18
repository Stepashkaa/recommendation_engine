from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import Dict, Any

import numpy as np

from .db import get_db
from .schemas import GenerateRequest, MlRecoResponse, MlRecoItem
from .queries import SQL_SEARCH, SQL_LAST_VIEWS, SQL_LAST_BOOKINGS, SQL_CANDIDATES
from .ranker import matches_filters, score_candidate as heuristic_score
from .model_store import get_model, reload_model
from .ml_features import calc_features, build_city_weight_from_history, FEATURE_NAMES

app = FastAPI(title="Recommendation Engine", version="1.0")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": get_model() is not None}


@app.post("/admin/reload-model")
def admin_reload_model():
    # можешь потом защитить секретом/токеном
    m = reload_model()
    return {"reloaded": m is not None, "trained_at": (m.trained_at if m else None), "rows": (m.rows if m else None)}


@app.post("/recommendations/generate", response_model=MlRecoResponse)
def generate(req: GenerateRequest, db: Session = Depends(get_db)):
    limit = int(req.limit or 100)
    limit = max(1, min(limit, 300))

    # 1) search
    try:
        row = db.execute(SQL_SEARCH, {"search_id": req.searchId}).mappings().first()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DB error: {e}")
    if not row:
        raise HTTPException(status_code=404, detail=f"UserSearch not found: {req.searchId}")
    search: Dict[str, Any] = dict(row)

    user_id = search["user_id"]

    # 2) history -> city weights
    bookings = db.execute(SQL_LAST_BOOKINGS, {"user_id": user_id, "limit": 10}).mappings().all()
    views = db.execute(SQL_LAST_VIEWS, {"user_id": user_id, "limit": 20}).mappings().all()
    city_weight = build_city_weight_from_history(
        bookings=[dict(b) for b in bookings],
        views=[dict(v) for v in views]
    )

    # 3) candidates
    candidates = db.execute(SQL_CANDIDATES, {"limit": 800}).mappings().all()
    candidates = [dict(c) for c in candidates]

    filtered = [c for c in candidates if matches_filters(c, search)]

    if not filtered:
        return MlRecoResponse(searchId=req.searchId, items=[])

    model_bundle = get_model()

    scored = []

    if model_bundle is not None and getattr(model_bundle, "pipeline", None) is not None:
        # ML scoring
        X = []
        ids = []
        for c in filtered:
            feats = calc_features(c, search, city_weight)
            X.append(feats)
            ids.append(int(c["tour_departure_id"]))

        X = np.array(X, dtype=float)

        # predict_proba -> вероятность класса 1
        try:
            proba = model_bundle.pipeline.predict_proba(X)[:, 1]
        except Exception as e:
            # если модель сломалась — fallback
            proba = None
            print(f"[engine] model error -> fallback: {e}")

        if proba is not None:
            for tid, sc in zip(ids, proba.tolist()):
                scored.append((tid, float(round(sc, 4))))
        else:
            for c in filtered:
                tid = int(c["tour_departure_id"])
                sc = float(heuristic_score(c, search, city_weight))
                scored.append((tid, sc))
    else:
        # fallback scoring
        for c in filtered:
            tid = int(c["tour_departure_id"])
            sc = float(heuristic_score(c, search, city_weight))
            scored.append((tid, sc))

    scored.sort(key=lambda x: x[1], reverse=True)
    scored = scored[:limit]

    return MlRecoResponse(
        searchId=req.searchId,
        items=[MlRecoItem(tourDepartureId=tid, score=sc) for tid, sc in scored]
    )
