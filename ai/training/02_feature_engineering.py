"""
DRYAD Feature Engineering
Aggregates quadrant-level TAMASA data to household level and engineers features.
"""


import logging
from pathlib import Path

import pandas as pd


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROCESSED_PATH = Path("data\processed")


def load_clean():
    """ load cleaned parquet from step 01"""
    path = PROCESSED_PATH / "tamasa_clean.parquet"
    if not path.exists():
        logger.error(f"File not found: {path}. Run 01_data_loader.py first")
        return None
    df = pd.read_parquet(path)
    logger.info(f"Loaded clean: {df.shape}")
    return df


def aggregate_to_household(df):
    """
    Aggregate quadrant-level rows into one row per household.
    Numeric measurements → mean across quadrants.
    Household metadata → first non-null.
    """

    agg_dict ={
        'Zone': 'first',
        'Districts': 'first',
        'Kebele': 'first',
        'Farmer Estimate Area (ha)': 'first',
        'GPS Measured Area (ha)': 'first',
        'Row Distance (cm)': 'first',
        'Plant Distance (cm)': 'first',
        'Plant no. per hill': 'first',
        'Stands /16m2': 'mean',
        'Crop Stands /ha': 'mean',
        'Cob no /16m2': 'mean',
        'No cobs/ha': 'mean',
        'Moisture Cont (%)': 'mean',
        'Grain yield (kg/ha)': 'mean',
        'Barcodes-soil (0-20cm)': 'first',
        'Barcodes-soil (20-50cm)': 'first',
    }

    # keep only existing keys
    agg_dict = {k: v for k, v in agg_dict.items() if k in df.columns}

    hh = df.groupby('HH-ID').agg(agg_dict).reset_index()

    logger.info(f"aggregated to household level: {hh.shape}")
    logger.info(f" rows wwith yield: {hh['Grain yield (kg/ha)'].notna().sum()}")
    logger.info(f"zone distribution: \n{hh['Zone'].value_counts().to_string()}")

    return hh

def save(hh):
    out_path = PROCESSED_PATH / "tamasa_hh_level.parquet"
    hh.to_parquet(out_path)
    logger.info(f"Saved: {out_path}")

def main():
    logger.info("=" * 60)
    logger.info("DRYAD Feature Engineering")
    logger.info("=" * 60)

    df = load_clean()
    if df is None:
        return

    hh = aggregate_to_household(df)
    save(hh)

if __name__ == "__main__":
    main()



