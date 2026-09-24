from fastapi import APIRouter

from api.models.schemas import HealthResponse
from api.services.recommender import get_recommender


router = APIRouter()

VERSION = "0.1.0"

@router.get("/health", response_model=HealthResponse)
def health():
    try: 
        rec = get_recommender()
        loaded = rec.model is not None
    except Exception:
        loaded = False

    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        version=VERSION
    )