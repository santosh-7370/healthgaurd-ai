# Lifestyle Health Risk Predictor

Predicts Low / Moderate / High health risk from age, gender, BMI, smoking,
alcohol, physical activity, sleep, chronic disease history and stress, then
gives personalised advice for each risk factor.

## Setup (macOS, Apple Silicon)

```bash
brew install python@3.11 libomp
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python train.py          # trains 4 models, saves model.joblib + results.json
python explain.py        # optional: SHAP plot -> shap_importance.png
streamlit run app.py     # opens http://localhost:8501
```

## Files

- `train.py`    preprocessing, model comparison, saves the best model
- `advice.py`   rule-based recommendations per risk factor
- `app.py`      Streamlit interface
- `explain.py`  SHAP feature importance

Note: the "None" value in Chronic Disease History must not be read as missing,
so the CSV is loaded with `keep_default_na=False`.

Educational project only, not medical advice.
