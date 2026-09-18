"""
DRYAD Data Loader
Loads TAMASA Ethiopia APS 2016 crop-cut data and produces a clean parquet.
"""


import logging
from pathlib import Path
import warnings

import numpy as np
import pandas as pd


warnings.filterwarnings('ignore', category=FutureWarning)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RAW_PATH = Path("data/raw/TAMASA_ET_CC_2016F.xlsx")
PROCESSED_PATH = Path("data/processed")
PROCESSED_PATH.mkdir(parents=True, exist_ok=True)

def load_raw():
    # load the revised date sheet from the TAMASA excel file
    file_path = RAW_PATH

    if not file_path.exists():
        logger.error(f"file not found: {file_path}")
        logger.info("Expected layout: data/raw/TAMASA_ET_CC_2016F.xlsx")
        return None

    df = pd.read_excel(file_path, sheet_name="Revised_Data")
    logger.info(f"Loaded raw: {df.shape}")
    return df

def clean(df):
    # clean and restructure the raw TAMASA data

    # 1. forward fill household level columns
    hh_cols =[
        'Zone', 'Districts', 'Kebele', 'Community', 'Data', 'HH-ID',
        'Farmer Estimate Area(ha)', 'GPS Measured Area(ha)',
        'Row Distance (cm)', 'Plant Distance (cm)', 'Plant no. per hill',
        'Barcodes-soil (0-20cm)', 'Barcodes-soil(20-50cm)'
    ]

    existing_hh_cols = [ c for c in hh_cols if c in df.columns]
    df[existing_hh_cols] = df[existing_hh_cols].ffill()

    # 2. drop rows withoug a household id
    df = df[df['HH-ID'].notna()].copy()

    # 3. drop unnamed columns
    df = df.drop(
        columns=[c for c in df.columns if str(c).startswith('Unnamed')],
        errors='ignore'
    )

    # 4. coerce numeric columns, treating "none"/"n/a"/"" as NaN
    numeric_cols = [
        'Farmer Estimate Area (ha)', 'GPS Measured Area (ha)',
        'Row Distance (cm)', 'Plant Distance (cm)', 'Plant no. per hill',
        'Quadrant no.', 'Stands /16m2', 'Crop Stands /ha',
        'Cob no /16m2', 'No cobs/ha', 'Moisture Cont (%)',
        'Field weight of 3 cobs (kg)', 'Grain Weight of 3 cobs  (kg) (U)',
        'Field weight of remaining cobs (kg)', 'Total weight of cobs/16m2',
        'Grain yield (kg/16m2)', 'Grain yield (kg/ha)'
    ]
    bad_strings = ['none', 'None', 'NONE', 'n/a', 'N/A', 'na', '', ' ', 'nan']

    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].replace(bad_strings, np.nan)
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # 5. force remaining object columns to string
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].astype(str)

    logger.info(f"Cleaned: {df.shape}")
    logger.info(f"Unique household: {df['HH-ID'].nunique()}")
    logger.info(f"Rows with yield: {df['Grain yield (kg/ha)'].notna().sum()}")

    return df

def save(df):
    """ save cleaned data."""
    out_path = PROCESSED_PATH / "tamasa_clean.parquet"
    df.to_parquet(out_path)
    logger.info(f"Saved: {out_path}")

def main():
    logger.info("=" * 60)
    logger.info("DRYAD Data Loader")
    logger.info("=" * 60)

    df = load_raw()
    if df is None:
        return

    df = clean(df)
    save(df)


if __name__ == "__main__":
    main()




