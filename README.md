# MediPredict AI

Explore a research prototype that combines endoscopy images and symptom models for health risk assessment. For educational use only.

## Local setup

Use a Python virtual environment and install `python -m pip install flask tensorflow numpy pillow joblib scikit-learn python-dotenv google-genai`. The scaler alone is insufficient. Supply compatible `gi_model_best.keras`, `symptom_gi_model.keras`, `symptom_cardio_model.keras` and `symptom_metabolic_model.keras` in `models/` before running `python app.py`. Use synthetic data only.
