"""
DRYAD Part 1 — Baseline Maize Yield Prediction
Trained on TAMASA Ethiopia APS 2016 (333 households, 3 zones)
"""

import logging
import joblib
import lightgbm as lgb
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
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

    # lightGBM regressor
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

    # train with early stopping
    model.fit(
        X_train_scaled, y_train,
        eval_set=[(X_test_scaled, y_test)],
        eval_metric='mae',
        callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)]
    )

    # evaluate
    y_pred = model.predict(X_test_scaled)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test,y_pred))
    r2 = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

    print("\n" + "="*60)
    print("MODEL EVALUATION — Baseline Yield Prediction")
    print("="*60)
    print(f"MAE:  {mae:,.2f} kg/ha")
    print(f"RMSE: {rmse:,.2f} kg/ha")
    print(f"R²:   {r2:.4f}")
    print(f"MAPE: {mape:.2f}%")
    print(f"Mean actual yield: {y_test.mean():,.2f} kg/ha")
    print(f"Mean predicted:    {y_pred.mean():,.2f} kg/ha")

    # feature importance
    importance = pd.DataFrame({
        'feature' : X.columns,
        'importance' : model.feature_importances_
    }).sort_values('importance', ascending=False)

    print("\n" + "="*60)
    print("FEATURE IMPORTANCE")
    print("="*60)
    print(importance.to_string(index=False))

    return model, scaler, X_train, X_test, y_train, y_test, importance

def cross_validate(X,y):
    """ 5 fold cross validation"""
    logger.info("\nRunning 5 fold cross validation ")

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


def main():
    logger.info("="*60)
    logger.info("DRYAD - Part 1 training: Baseline Yield Prediction")
    logger.info("="*60)

    df = load_data()
    X, y, feature_cols = engineer_features(df)

    # cross validation
    cv_scores = cross_validate(X, y)

    # train final model
    model, scaler, X_train, X_test, y_train, y_test, importance = train_model(X, y)

    # save atifacts
    joblib.dump(model, MODEL_PATH / "yield_model.pkl")
    joblib.dump(scaler, MODEL_PATH / "yield_scaler.pkl")
    pd.Series(feature_cols).to_csv(MODEL_PATH / "yield_feature.csv", index=False, header=False)

    logger.info(f"\n✅ Model saved: {MODEL_PATH / 'yield_model.pkl'}")
    logger.info(f"✅ Scaler saved: {MODEL_PATH / 'yield_scaler.pkl'}")
    logger.info(f"✅ Features saved: {MODEL_PATH / 'yield_features.csv'}")

if __name__ == "__main__":
    main()

    
