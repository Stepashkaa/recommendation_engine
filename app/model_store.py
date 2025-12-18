from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Optional, Any

import joblib


@dataclass
class ModelBundle:
    pipeline: Any          # sklearn Pipeline
    feature_names: list[str]
    trained_at: str | None = None
    rows: int | None = None


_LOCK = RLock()
_CACHED: Optional[ModelBundle] = None

# model path: <project_root>/models/model.joblib
MODEL_PATH = (Path(__file__).resolve().parent.parent / "models" / "model.joblib")


def load_model_from_disk(path: Path = MODEL_PATH) -> Optional[ModelBundle]:
    if not path.exists():
        return None
    obj = joblib.load(path)

    # Ожидаем, что train.py сохранит dict
    if isinstance(obj, dict) and "pipeline" in obj and "feature_names" in obj:
        return ModelBundle(
            pipeline=obj["pipeline"],
            feature_names=list(obj["feature_names"]),
            trained_at=obj.get("trained_at"),
            rows=obj.get("rows"),
        )

    # fallback: если вдруг сохранили просто pipeline
    return ModelBundle(pipeline=obj, feature_names=[])


def get_model() -> Optional[ModelBundle]:
    global _CACHED
    with _LOCK:
        if _CACHED is None:
            _CACHED = load_model_from_disk()
        return _CACHED


def reload_model() -> Optional[ModelBundle]:
    global _CACHED
    with _LOCK:
        _CACHED = load_model_from_disk()
        return _CACHED
