# AgriSmart AI - Project Report

## Student details

- Student name: [Add name]
- Roll number: [Add roll number]
- Department / course: [Add department and course]
- Institution: [Add college name]
- Project guide: [Add guide name]
- Academic year: [Add academic year]

## Abstract

AgriSmart AI is a web-based farmer support portal built with Python and Flask. It combines a crop leaf image classification workflow, weather lookup, soil reading records, farmer accounts, and links to agriculture scheme resources in one interface. The application stores farmer accounts and soil records in a local SQLite database. For crop disease classification, it uses a local PyTorch image classifier trained from the supplied Kaggle tomato leaf folders and runs inference on the server CPU. Explanatory text is mapped to supported model labels to make results easier to understand. The application is an educational decision-support prototype; it does not replace expert diagnosis or official agricultural advice.

## Problem statement

Farmers often need to consult several sources for basic crop, weather, and soil information. This project demonstrates a single web portal for recording soil readings, checking a tomato leaf image against the locally trained Kaggle classifier, checking local weather, and finding official scheme information.

## Objectives

1. Provide a simple farmer registration and login flow.
2. Demonstrate image upload and Kaggle-trained tomato disease classification.
3. Present current weather and a short forecast for a searched location.
4. Save soil test readings for later reference.
5. Direct users to official scheme information.

## System modules

### Farmer account module

Registration creates a generated Farmer ID and stores a Werkzeug password hash. Login creates a Flask session. Form submissions use CSRF protection.

### Crop disease module

The app validates uploaded image content, normalizes it to JPEG, and sends it to a local PyTorch CNN trained from the Kaggle tomato dataset. The classifier has four supported labels: Early Blight, Late Blight, Septoria Leaf Spot, and Healthy. The page displays the predicted label, confidence score, and explanatory note. It runs on the server CPU and does not fetch model weights at prediction time.
### Weather module

The browser requests a location from Open-Meteo geocoding and then requests current conditions and a five-day forecast. Location names are escaped before insertion into the page. An internet connection is required.

### Soil module

A farmer can save nitrogen, phosphorus, potassium, and pH values. The app applies numeric range checks and stores readings in SQLite. It displays the most recent reading for the signed-in farmer. It does not infer fertilizer requirements.

### Scheme information module

The page links to government scheme resources. It does not determine eligibility or submit applications.

## Architecture

```text
Browser
  |-- Flask pages and forms
  |-- Open-Meteo APIs for weather
  v
Flask application
  |-- SQLite: farmers and soil checks
  |-- Pillow: uploaded image validation and normalization
  |-- PyTorch: local CNN image classification
  v
Local model weights trained from the Kaggle tomato images
```

## Tools and technologies

- Python 3.10 or newer
- Flask and Flask-WTF
- SQLite
- Pillow
- PyTorch local image classifier
- Open-Meteo public API
- HTML, CSS, and JavaScript

## Installation and execution

1. Create a Python virtual environment.
2. Install packages with `python -m pip install -r requirements.txt`.
3. Start the app with `python app.py`.
4. Open `http://127.0.0.1:5000` in a browser.
5. Register a farmer account and use the dashboard modules.

Disease inference uses the locally trained model and does not require a model download. Weather lookups require an internet connection.

## Data storage

Farmer accounts and soil checks are stored in `agri_smart.db`. Uploaded images are stored in `uploads/`. Both locations are local to the project installation. If provided locally, the dataset/Tomato_Late_blight directory supplies the four tomato classes used to train the disease classifier; the dataset is not included in the public repository.

## Limitations

- The classifier supports Tomato: Early Blight, Late Blight, Septoria Leaf Spot, and Healthy.
- A model output can be incorrect; its confidence score is not a guarantee of correctness.
- The explanatory text is a static mapping, not a personalized agronomy recommendation.
- Soil values are stored but are not interpreted against crop, soil type, or laboratory units.
- Weather and scheme information depend on external services and official sources.
- The bundled Flask development server is intended for local demonstrations, not public production hosting.

## Future scope

- Evaluate the classifier with a documented local validation set and report measured metrics.
- Add crop-specific guidance reviewed by agricultural specialists.
- Add export and history views for soil measurements.
- Add localization and accessibility review for target users.
- Deploy behind HTTPS with a production WSGI server and managed database.

## Conclusion

AgriSmart AI demonstrates how web development, local data storage, external weather services, and locally trained tomato image classification can be combined in a farmer support portal. Its output should be treated as an educational aid and verified through qualified local advice.




