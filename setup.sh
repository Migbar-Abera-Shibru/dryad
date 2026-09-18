#!/bin/bash
# setup.sh - DRYAD Project Setup

echo "🚀 Setting up DRYAD project..."

# Create directories
mkdir -p data/raw data/processed ai/training ai/models ai/inference \
         api/routes api/models api/services sms tests scripts docs

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install core dependencies
pip install pandas numpy scikit-learn lightgbm joblib fastapi uvicorn \
            pydantic twilio pyreadstat python-dotenv pytest httpx

# Create .env template
cat > .env.example << EOF
# DRYAD Environment Variables
# Copy to .env and fill in values

# Twilio Credentials
TWILIO_ACCOUNT_SID=your_account_sid
TWILIO_AUTH_TOKEN=your_auth_token
TWILIO_PHONE_NUMBER=your_twilio_number

# API Settings
API_HOST=0.0.0.0
API_PORT=8000

# Model Path
MODEL_PATH=ai/models/dryad_model.pkl

# Languages supported
PRIMARY_LANGUAGE=am
SECONDARY_LANGUAGE=om
EOF

# Copy .env.example to .env if it doesn't exist
if [ ! -f .env ]; then
    cp .env.example .env
    echo "📝 Created .env file - please update with your credentials"
fi

echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "1. Place ESPS-5 .dta files in data/raw/"
echo "2. Update .env with your Twilio credentials"
echo "3. Run: python ai/training/01_data_loader.py"
echo "4. Run: python ai/training/02_feature_engineering.py"
echo "5. Run: python ai/training/03_train_model.py"