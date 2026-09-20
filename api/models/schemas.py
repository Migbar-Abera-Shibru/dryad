"""
Request and response schemas for the DRYAD inference API.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field


class FarmerInput(BaseModel):
    """What the farmer provides (via SMS, USSD, or direct API call)."""
    zone: Literal['Jimma', 'West Shoa', 'East Wollega'] = Field(
        ..., description="Agro-ecological zone"
    )
    plot_area_ha: float = Field(
        ..., gt=0, le=10, description="Plot size in hectares"
    )
    row_distance_cm: float = Field(
        ..., gt=0, le=200, description="Distance between rows (cm)"
    )
    plant_distance_cm: float = Field(
        ..., gt=0, le=200, description="Distance between plants (cm)"
    )
    plants_per_hill: int = Field(
        ..., ge=1, le=5, description="Number of plants per hill"
    )
    plant_density: Optional[float] = Field(
        None, description="Plants per hectare (optional — estimated if missing)"
    )
    cob_density: Optional[float] = Field(
        None, description="Cobs per hectare (optional — estimated if missing)"
    )
    moisture_pct: Optional[float] = Field(
        None, ge=0, le=50, description="Grain moisture content (%)"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "zone": "Jimma",
                "plot_area_ha": 0.25,
                "row_distance_cm": 75,
                "plant_distance_cm": 25,
                "plants_per_hill": 2,
                "plant_density": 50000,
                "cob_density": 58000,
                "moisture_pct": 15.4
            }
        }

class RecommendationResponse(BaseModel):
    """What the API returns."""
    baseline_yield_kg_ha: float = Field(..., description="Predicted yield under current practice")
    intercrop_yield_kg_ha: float = Field(..., description="Predicted yield with intercropping")
    improvement_pct: float = Field(..., description="Percentage yield improvement")
    ler_used: float = Field(..., description="Land Equivalent Ratio applied")
    recommended_action: str = Field(..., description="Human-readable recommendation")
    crop_pairing: str = Field(..., description="Recommended intercrop pairing")
    confidence: str = Field(..., description="Confidence level (low/medium/high)")
    disclaimer: str = Field(..., description="Model limitation disclaimer")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str

