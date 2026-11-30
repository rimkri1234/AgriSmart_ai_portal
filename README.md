# AgriSmart AI - Farmer Support Portal

AgriSmart AI is a student project that provides a farmer dashboard with crop leaf classification, local weather, soil reading records, and links to Indian government agriculture schemes.

## Features

- Farmer registration and login with hashed passwords
- Per-farmer soil NPK and pH record storage in SQLite
- Soil image upload with a limited color observation and nutrient guidance based on the farmer's latest saved soil readings
- Fertilizer screening notes that explain NPK/pH flags, the method's advantages and limitations, and safe next steps
- Leaf image classification with explanatory text for supported disease labels
- Weather lookup and five-day forecast using Open-Meteo
- Links to official farmer scheme resources
- CSRF protection for form submissions and validation of uploaded images

## Technology

- Python and Flask
- SQLite
- PyTorch local image classifier
- Pillow for image validation and normalization
- Open-Meteo geocoding and forecast APIs
- HTML, CSS, and JavaScript

## Project structure

- `app.py` - Flask routes, authentication, database setup, and upload handling
- `models/crop_disease.py` - local PyTorch classifier and result descriptions
- `templates/` and `static/` - web pages and styling
- `agri_smart.db` - local SQLite data, created automatically and excluded from Git
- `uploads/` - validated image previews, excluded from Git
- `dataset/` - local Kaggle tomato leaf images used to train the classifier; not included in the public repository

## Run locally (Windows PowerShell)

1. Install Python 3.10 or newer.
2. Open this folder in VS Code or a terminal.
3. Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If activation is blocked, use Command Prompt and run `.venv\Scripts\activate.bat`.

4. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

5. Start the portal:

   ```powershell
   python app.py
   ```

6. Open `http://127.0.0.1:5000`, create an account, and sign in.

The SQLite database is created automatically as `agri_smart.db`. It is local to this installation. Use the same Python interpreter for dependency installation and for starting the app.

## Crop disease model

The disease page uses a local PyTorch CNN trained from the four tomato classes in dataset/Tomato_Late_blight/: Late Blight, Early Blight, Septoria Leaf Spot, and Healthy. The model weights are included; the Kaggle training images are not. To train or retrain the model, provide the dataset locally and run python train_model.py. The generated models/crop_disease_model.pth is used for predictions, so prediction does not download a model from Hugging Face. The page currently supports Tomato.

This classifier is educational decision support, not a confirmed diagnosis. Results can be wrong; confirm suspected disease and treatment with a qualified local agriculture professional.

## Soil image guidance

The soil page accepts JPG, PNG, and WEBP images and can reuse the signed-in farmer's latest saved NPK/pH readings for general guidance. The local image check reports brown-tone pixels only; it does not identify soil, measure nutrients, or replace a lab test. Enter all four soil-test values to save a new reading and receive recommendations based on those values. Confirm fertilizer type and rates with a local agriculture professional.

## Fertilizer screening guide

The fertilizer page uses broad demonstration triggers (N below 50, P below 40, K below 40 in the entered unit; pH below 6 or above 8) to flag values for review. These thresholds are not calibrated for every soil-test unit, crop, laboratory method, region, or growth stage. A crop name labels the saved recommendation but does not currently change the thresholds. The page does not convert units, diagnose a deficiency, or calculate product amounts or application timing. "Not flagged" does not mean that nutrients are balanced. Use the units and recommendations from an official soil report, and ask a local KVK or agriculture officer for crop- and field-specific rates before applying amendments or fertilizer.
## Weather

The weather page uses Open-Meteo geocoding and forecast services. It requires an internet connection and does not require an API key. Weather data can change; follow local advisories before irrigation or spraying.

## Data and privacy

- Farmer accounts and soil readings are stored in the local SQLite database.
- Uploaded leaf images are normalized and saved under `uploads/` so the result can be previewed. The folder is excluded from Git by `.gitignore`.
- Do not include a populated database or private uploads in a public submission.
- The Kaggle dataset/Tomato_Late_blight images are local training inputs and are not included in this repository. Uploaded images are not used for further training.

## Security and limitations

The app generates a random session secret if `AGRISMART_SECRET_KEY` is not set. For stable sessions across restarts, set a private, random value in that environment variable (PowerShell example: `$env:AGRISMART_SECRET_KEY = (python -c "import secrets; print(secrets.token_hex(32))")`). Set `AGRISMART_HTTPS_ONLY=1` only when serving the site over HTTPS. The built-in Flask server is for local demonstration; use a production WSGI server and HTTPS for deployment.

This project does not provide laboratory soil interpretation, guaranteed disease diagnosis, scheme eligibility decisions, or locally tailored pesticide instructions. Scheme availability and eligibility must be confirmed on official government sites.





