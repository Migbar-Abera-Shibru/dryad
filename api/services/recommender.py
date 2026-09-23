"""
Core inference logic for DRYAD.
Loads the trained LightGBM model and generates recommendations.
"""
import logging
from pathlib import Path

import joblib
import pandas as pd

from api.models.schemas import FarmerInput, RecommendationResponse
from api.services.crop_logic import get_confidence, get_crop_pairing, get_disclaimer, get_ler


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "ai" / "models"

class Recommender:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_name = None
        self.load_models()

    def load_models(self):
        # load model, scaler and feature names from disk
        model_path = MODEL_DIR / "yield_model.pkl"
        scaler_path = MODEL_DIR / "yield_scaler.pkl"
        feature_path = MODEL_DIR / "yield_features.csv"

        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.feature_names = pd.read_csv(self.feature_path, header=None[0].tolist())

        logger.info(f"Loaded model with {len(self.feature_names)} features")

    def _engineer(self, inp: FarmerInput) -> pd.DataFrame:
        # convert FramerInput into a feature row matching training schema
        zone_map = {'Jimma': 0, 'West Shoa': 1, 'East Wollega': 2}
        zone_encoded = zone_map.get(inp.zone, -1)


        #if densities missing, estimate from geometry
        if inp.plant_density is None:
            plant_area_m2 = (inp.row_distance_cm * inp.plant_distance_cm) / 10000
            if plant_area_m2 > 0:
                plant_density = (10000 / plant_area_m2) * inp.plants_per_hill
            else:
                plant_density = 50000

        else:
            plant_density = inp.plant_density

        if inp.cob_density is None:
            cob_density = plant_density * 1.1 #typical cob to plant ratio
        else:
            cob_density = inp.cob_density

        cob_per_plant = cob_density / plant_density if plant_density > 0 else 1.0

        plant_area_cm2 = (
            inp.row_distance_cm * inp.plant_distance_cm / inp.plants_per_hill
            if inp.plants_per_hill > 0 else 1875
        )

        moisture = inp.moisture_pct if inp.moisture_pct is not None else 15.4

        row = {
            'zone_encoded': zone_encoded,
            'plot_area_ha': inp.plot_area_ha,
            'plant_density': plant_density,
            'cob_density': cob_density,
            'cob_per_plant': cob_per_plant,
            'plant_area_cm2': plant_area_cm2,
            'Row Distance (cm)': inp.row_distance_cm,
            'Plant Distance (cm)': inp.plant_distance_cm,
            'Plant no. per hill': inp.plants_per_hill,
            'Moisture Cont (%)': moisture,
        }

        # order columns to match training
        return pd.DataFrame([row])[self.feature_names]

    def predict(self, inp: FarmerInput, language: str = 'en') -> RecommendationResponse:
        # generate a full recommendation
        # build feature vector
        X = self._engineer(inp)
        X_scaled = self.scaler.transform(X)

        # predict baseline yield
        baseline = float(self.model.predict(X_scaled)[0])
        baseline = max(baseline, 500) #floor to avoid nonsense

        # apply diversification multiplier
        ler = get_ler(inp.zone)
        intercrop_yield = baseline * ler
        improvement = (ler - 1) * 100

        # build recommendation text
        pairing = get_crop_pairing(inp.zone, language)
        confidence = get_confidence(inp.zone)
        disclaimer = get_disclaimer(language)

        if language == 'am':
            action = (
                f"የአሁኑ ምርት ግምት: {baseline:,.0f} ኪሎ/ሄክታር. "
                f"በኢንተርክሮፕ ({pairing}): ~{intercrop_yield:,.0f} ኪሎ/ሄክታር "
                f"(+{improvement:.0f}%)."
            )
        else: 
            action = (
                f"Current yield estimate: {baseline:,.0f} kg/ha. "
                f"With intercropping ({pairing}): ~{intercrop_yield:,.0f} kg/ha "
                f"(+{improvement:.0f}%)."
            )

        return RecommendationResponse(
            baseline_yield_kg_ha=round(baseline, 2),
            intercrop_yield_kg_ha=round(intercrop_yield, 2),
            improvement_pct=round(improvement, 2),
            ler_used=ler,
            recommended_action=action,
            crop_pairing=pairing,
            confidence=confidence,
            disclaimer=disclaimer
        )

    # singleton instance
    _recommender = None

    def get_recommender() -> Recommender:
        global _recommender
        if _recommender is None:
            _recommender = Recommender()
        return _recommender


