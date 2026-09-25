# scripts/describe_data.py
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "tamasa_hh_level.parquet")
df = df.dropna(subset=['Grain yield (kg/ha)'])

cols = [
    'Crop Stands /ha',
    'No cobs/ha',
    'Moisture Cont (%)',
    'Row Distance (cm)',
    'Plant Distance (cm)',
    'Plant no. per hill',
    'GPS Measured Area (ha)',
    'Grain yield (kg/ha)',
]

print(df[cols].describe().round(2).to_string())
print(f"\nHouseholds: {len(df)}")
print(f"\nZone distribution:\n{df['Zone'].value_counts().to_string()}")