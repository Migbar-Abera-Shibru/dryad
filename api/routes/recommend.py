from fastapi import APIRouter, Query

from api.models.schemas import FarmerInput, RecommendationResponse
from api.services.recommender import get_recommender


router = APIRouter()

@router.post("/recommend", response_model=RecommendationResponse)
def recommend(
    inp: FarmerInput,
    language: str = Query("en", regex="^(en|am)$"),
):
    """
    Generate a yield and diversification recommendation.

    Language: `en` (English) or `am` (Amharic).
    """
    rec = get_recommender()
    return rec.predict(inp, language=language)