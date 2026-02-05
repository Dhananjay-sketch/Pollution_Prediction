# Pollution Prediction System

A beginner-friendly machine learning project to predict Air Quality Index (AQI) using pollution parameters such as PM2.5, PM10, NO2, SO2, CO, etc.

## Project Structure

```
PollutionPrediction/
+-- data/
¦   +-- pollution_data.csv
+-- model/
¦   +-- train_model.py
¦   +-- pollution_model.pkl
+-- app.py
+-- templates/
¦   +-- index.html
¦   +-- result.html
+-- static/
¦   +-- style.css
+-- requirements.txt
+-- README.md
```

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Place your dataset at:

```
data/pollution_data.csv
```

The dataset must include an AQI target column. By default, the script expects `aqi`.

## Train the Model

```bash
python model/train_model.py
```

This will train Linear Regression and Random Forest models, evaluate them, choose the best one, and save it to `model/pollution_model.pkl`.

## Run the Web App

```bash
python app.py
```

Open your browser at:

```
http://127.0.0.1:5000
```

## Notes

- The training script handles missing values with median imputation.
- Only numeric columns (except the target) are used as features.
- The prediction is mapped into levels: Good, Moderate, Poor, Severe.

