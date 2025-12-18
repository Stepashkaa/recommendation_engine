from pydantic import BaseModel
from typing import List, Optional

class GenerateRequest(BaseModel):
    searchId: int
    limit: int = 100

class MlRecoItem(BaseModel):
    tourDepartureId: int
    score: float

class MlRecoResponse(BaseModel):
    searchId: int
    items: List[MlRecoItem]
