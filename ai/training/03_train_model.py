"""
DRYAD Part 1 - Baseline Maize Yield Prediction
Trained on TAMASA Ethiopia APS 2016 (333 households, 3 zones)
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Anchor to project root (dryad/)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "ai" / "models"
MODEL_PATH.mkdir(parents=True, exist_ok=True)


def load_data():
    """Load household-level aggregated data."""
    df = pd.read_parquet(DATA_PATH / "tamasa_hh_level.parquet")
    logger.info(f"Loaded {len(df)} households")

    df = df.dropna(subset=['Grain yield (kg/ha)'])
    logger.info(f"After dropping NaN yield: {len(df)} households")
    return df


def engineer_features(df):
    """Engineer features from TAMASA household-level data."""
    df = df.copy()

    # Zone as categorical
    zone_map = {'Jimma': 0, 'West Shoa': 1, 'East Wollega': 2}
    df['zone_encoded'] = df['Zone'].map(zone_map).fillna(-1)

    # Plot area
    df['plot_area_ha'] = df['GPS Measured Area (ha)'].fillna(
        df['Farmer Estimate Area (ha)']
    )

    # Densities (already per hectare in source)
    df['plant_density'] = df['Crop Stands /ha']
    df['cob_density'] = df['No cobs/ha']

    # Cob-to-plant ratio
    df['cob_per_plant'] = df['cob_density'] / df['plant_density'].replace(0, np.nan)

    # Plant area (cm² per plant)
    df['plant_area_cm2'] = (
        df['Row Distance (cm)']
        * df['Plant Distance (cm)']
        / df['Plant no. per hill'].replace(0, np.nan)
    )

    feature_cols = [
        'zone_encoded',
        'plot_area_ha',
        'plant_density',
        'cob_density',
        'cob_per_plant',
        'plant_area_cm2',
        'Row Distance (cm)',
        'Plant Distance (cm)',
        'Plant no. per hill',
        'Moisture Cont (%)',
    ]

    X = df[feature_cols].copy()
    y = df['Grain yield (kg/ha)'].copy()

    X = X.fillna(X.median(numeric_only=True))

    logger.info(f"Features: {X.shape[1]} columns, {X.shape[0]} rows")
    logger.info(f"Feature columns: {feature_cols}")

    return X, y, feature_cols


def train_model(X, y):
    """Train LightGBM regressor."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    logger.info(f"Train: {len(X_train)} | Test: {len(X_test)}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        num_leaves=15,
        min_child_samples=10,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=-1
    )
    model.fit(
        X_train_scaled, y_train,
        eval_X=X_test_scaled,
        eval_y=y_test,
        eval_metric='mae',
        callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)]
    )


    y_pred = model.predict(X_test_scaled)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

    print("\n" + "=" * 60)
    print("MODEL EVALUATION - Baseline Yield Prediction")
    print("=" * 60)
    print(f"MAE:  {mae:,.2f} kg/ha")
    print(f"RMSE: {rmse:,.2f} kg/ha")
    print(f"R2:   {r2:.4f}")
    print(f"MAPE: {mape:.2f}%")
    print(f"Mean actual yield: {y_test.mean():,.2f} kg/ha")
    print(f"Mean predicted:    {y_pred.mean():,.2f} kg/ha")

    importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE")
    print("=" * 60)
    print(importance.to_string(index=False))

    return model, scaler


def cross_validate(X, y):
    """5-fold cross-validation."""
    logger.info("\nRunning 5-fold cross-validation...")
    model = lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        num_leaves=15,
        min_child_samples=10,
        random_state=42,
        verbosity=-1
    )
    scores = cross_val_score(
        model, X, y,
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        scoring='r2'
    )
    logger.info(f"CV R2 scores: {scores}")
    logger.info(f"Mean R2: {scores.mean():.4f} (+/- {scores.std():.4f})")
    return scores


def main():
    logger.info("=" * 60)
    logger.info("DRYAD - Part 1 Training: Baseline Yield Prediction")
    logger.info("=" * 60)

    df = load_data()
    X, y, feature_cols = engineer_features(df)

    cross_validate(X, y)

    model, scaler = train_model(X, y)

    joblib.dump(model, MODEL_PATH / "yield_model.pkl")
    joblib.dump(scaler, MODEL_PATH / "yield_scaler.pkl")
    pd.Series(feature_cols).to_csv(
        MODEL_PATH / "yield_features.csv", index=False, header=False
    )

    logger.info(f"\nModel saved: {MODEL_PATH / 'yield_model.pkl'}")
    logger.info(f"Scaler saved: {MODEL_PATH / 'yield_scaler.pkl'}")


if __name__ == "__main__":
    main()