"""
DRYAD Part 1 — Baseline Maize Yield Prediction
Trained on TAMASA Ethiopia APS 2016 (333 households, 3 zones)
"""

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_PATH = Path("data/processed")
MODEL_PATH = Path("ai/models")
MODEL_PATH.mkdir(parents=True, exist_ok=True)

def load_data():
    """ Load household-level aggregated data"""
    df = pd.read_parquet(DATA_PATH / "tamasa_hh_level.parquet")
    logger.info(f"Loaded {len(df)} households")

    # drop rows with no yield 
    df = df.dropna(subset=['Grain ield (kg/ha)'])
    logger.info(f"after dropping NaN yield: {len(df)} households")

    return df

def engineer_features(df):
    """
    Engineer features from raw TAMASA data.
    Keep it simple — tabular data, tabular model.
    """
    df = df.copy()

    # zone as categorical
    zone_map = {'Jimma': 0, 'West Shoa': 1, 'East Wollega': 2}
    df['zone_encoded'] = df['Zone'].map(zone_map)

    # plant density
    df['plant_density'] = df['Crop Stands /ha'].fillna(df['Stands/ 16m2'] * 6250)

    # cob density
    df['cob_density'] = df['No cobs/ha'].fillna(df['Cob no /16m2'] * 6250)

    # Cob-to-plant ratio (a proxy for plant health / pollination success) 
    df['cob_per_plant'] = df['cob_density'] / df['plant_density'].replace(0, np.nan)

    # Row x Plant spacing area (cm² per plant) 
    df['plant_area_cm2'] = df['Row Distance (cm)'] * df['Plant Distance (cm)'] / df['Plant no. per hill'].replace(0, np.nan)

    # Plot size 
    df['plot_area_ha'] = df['GPS Measured Area (ha)'].fillna(df['Farmer Estimate Area (ha)'])

    # feature matrix
    feature_cols = [
        'zone_encoded',
        'plot_area_ha',
        'Row Distance (cm)',
        'Plant Distance (cm)',
        'Plant no. per hill',
        'plant_density',
        'cob_density',
        'cob_per_plant',
        'plant_area_cm2',
        'Moisture Cont (%)',
    ]

    # keep only existing columns
    feature_cols = [c for c in feature_cols if c in df.columns]

    x = df[feature_cols].copy()
    y = df['Grain yield (kg/ha)'].copy()

    # fill remaining NaNs with medium
    X = X.fillna(X.median(numeric_only=True))

    logger.info(f"features: {X.shape[1]} columns, {X.shape[0]} rows")
    logger.info(f"feature columns: {feature_cols}")

    return X, y, feature_cols

def train_model(X,y):
    """Treain LightGBM regressor"""
    # train.test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    logger.info(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # scale features for coefficient interpretation, not required for LightGBM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)