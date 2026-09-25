"""
Zone-specific diversification multipliers and crop pairings.
Based on published Ethiopian intercropping research.
"""

# land equivalent ratios (LER) by Zone, from published studies
ZONE_LER = {
    'Jimma': 1.68, # maize lima bean intercropping for jimma zone study
    'West Shoa': 1.28, # maize common bean
    'East Wollega': 1.28 # nearerst published analog
}

# recommmended intercrop pairing by zone
ZONE_CORP_PAIRING = {
    'Jimma': 'maize + lima bean (or haricot bean)',
    'West Shoa': 'maize + haircot bean (or common bean)',
    'East Wollega': 'maize + haircot bean',
}

# Amharic translations of pairings
ZONE_CROP_PAIRING_AM = {
    'Jimma': 'በቆሎ + ባቄላ',
    'West Shoa': 'በቆሎ + ባቄላ',
    'East Wollega': 'በቆሎ + ባቄላ',
}

# confidence thresholds based on how representative the zone is in training data
ZONE_CONFIDENCE = {
    'Jimma': 'high', # 168 houselholds - most represented
    'West Shoa': 'medium', # 100 households
    'East Wollega': 'medium' # 65 households
}

DESCLAIMER = (
    "This is an estimate based on agronomic data from 333 Ethiopian households "
    "and published intercropping research. Actual yields vary with weather, soil, "
    "pest pressure, and management. Use this as a decision aid, not a guarantee."
)

DISCLAIMER_AM = (
    "ይህ ግምት ከ333 የኢትዮጵያ ቤተሰቦች የግብርና መረጃ እና ከታተሙ የኢንተርክሮፕ ጥናቶች የተገኘ ነው። "
    "ትክክለኛው ምርት እንደ የአየር ሁኔታ፣ የአፈር ሁኔታ፣ የተባይ ጫና እና አስተዳደር ይለያያል። "
    "ይህንን እንደ ውሳኔ ማገዢያ ይጠቀሙ፣ እንደ ዋስትና አይደለም።"
)

def get_ler(zone: str) -> float:
    # return zone specific LER. Defaults to 1.28 if zone unknown
    return ZONE_LER.get(zone, 1.28)

def get_crop_pairing(zone: str, language: str = 'en') -> str:
    # return zone specific intercrop pairing
    if language == 'am':
        return ZONE_CROP_PAIRING_AM.get(zone, ZONE_CROP_PAIRING_AM['West Shoa'])
    return ZONE_CORP_PAIRING.get(zone, ZONE_CORP_PAIRING['West Shoa'])

def get_confidence(zone: str) -> str:
    # return model confidence for this zone
    return ZONE_CONFIDENCE.get(zone, 'low')

def get_disclaimer(language: str = 'en') -> str:
    # return disclaimer text
    return DISCLAIMER_AM if language == 'am' else DESCLAIMER
