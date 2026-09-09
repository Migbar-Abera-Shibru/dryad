dryad/
├── README.md
├── LICENSE
├── .gitignore
├── docker-compose.yml
├── Dockerfile
│
├── data/
│   ├── raw/              # ESPS data (not committed)
│   │   └── README.md     # Instructions to download
│   ├── processed/        # cleaned training data
│   │   └── training_data.csv
│   └── crop_combinations.csv  # CIMMYT combinations
│
├── ai/
│   ├── training/
│   │   ├── 01_data_loader.py
│   │   ├── 02_feature_engineering.py
│   │   ├── 03_train_model.py
│   │   ├── 04_hyperparameter_tuning.py
│   │   └── train_pipeline.py
│   ├── models/
│   │   └── dryad_model.pkl  # trained model
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── model_loader.py
│   │   └── predictor.py
│   ├── crop_logic/
│   │   ├── __init__.py
│   │   ├── combinations.py
│   │   └── zone_mapping.py
│   └── evaluation/
│       ├── metrics.py
│       └── validate.py
│
├── api/
│   ├── __init__.py
│   ├── main.py           # FastAPI app
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── recommend.py
│   │   └── health.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py    # Pydantic models
│   ├── services/
│   │   ├── __init__.py
│   │   ├── recommender.py
│   │   └── translator.py
│   └── utils/
│       ├── __init__.py
│       ├── validators.py
│       └── formatters.py
│
├── sms/
│   ├── __init__.py
│   ├── webhook.py        # Twilio webhook
│   ├── ussd.py
│   └── messages.py       # Amharic/Oromo responses
│
├── tests/
│   ├── test_model.py
│   ├── test_api.py
│   └── test_integration.py
│
├── scripts/
│   ├── download_esps.py
│   ├── run_training.py
│   ├── start_server.sh
│   └── setup_venv.sh
│
└── docs/
    ├── architecture.md
    ├── api_reference.md
    ├── model_card.md
    └── user_guide.md


# Core
python>=3.10
numpy>=1.26
pandas>=2.0
scikit-learn>=1.4
lightgbm>=4.0
joblib>=1.3

# API
fastapi>=0.115
uvicorn>=0.30
pydantic>=2.5

# SMS
twilio>=9.0

# Data
requests>=2.31
pyreadstat>=1.2

# Dev
pytest>=8.0
black>=24.0