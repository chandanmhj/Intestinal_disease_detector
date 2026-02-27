import os
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import joblib
from dotenv import load_dotenv

from engines.risk_engine import generate_risk_report
from engines.fusion_engine import combine_risks
from engines.multi_condition_engine import compute_composite_index
from engines.explanation_engine import generate_explanation
from engines.llm_engine import generate_medical_response

load_dotenv()

MODEL_PATH = "models/gi_model_best.keras"
SCALER_PATH = "models/symptom_scaler.save"
UPLOAD_FOLDER = "static/uploads"
DATASET_PATH = "dataset"
IMG_SIZE = 224

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# In-memory history storage (demo purpose)
RISK_HISTORY = []

image_model = tf.keras.models.load_model(MODEL_PATH)
gi_symptom_model = tf.keras.models.load_model("models/symptom_gi_model.keras")
cardio_symptom_model = tf.keras.models.load_model("models/symptom_cardio_model.keras")
metabolic_symptom_model = tf.keras.models.load_model("models/symptom_metabolic_model.keras")

scaler = joblib.load(SCALER_PATH)
class_names = sorted(os.listdir(DATASET_PATH))


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/history')
def history():
    return render_template('history.html', history=RISK_HISTORY)


@app.route('/predict', methods=['POST'])
def predict():

    image_file = request.files['image']
    image_path = os.path.join(app.config['UPLOAD_FOLDER'], image_file.filename)
    image_file.save(image_path)

    img = load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    raw_predictions = image_model.predict(img_array)[0]
    image_report = generate_risk_report(raw_predictions, class_names)

    predicted_class = image_report["Predicted Condition"]
    visual_score = image_report["Visual Confidence (%)"]
    visual_level = image_report["Risk Level"]
    probabilities = image_report["Top Probability Distribution"]

    age = int(request.form.get('age', 0))
    smoking = 1 if request.form.get('smoking') == "yes" else 0
    alcohol = 1 if request.form.get('alcohol') == "yes" else 0
    pain = int(request.form.get('pain', 0))
    family = 1 if request.form.get('family') == "yes" else 0
    systolic_bp = int(request.form.get('systolic_bp', 120))
    diastolic_bp = int(request.form.get('diastolic_bp', 80))
    fasting_glucose = int(request.form.get('fasting_glucose', 90))
    hba1c = float(request.form.get('hba1c', 5.0))

    symptom_input = np.array([[
        age, smoking, alcohol, pain, family,
        systolic_bp, diastolic_bp, fasting_glucose, hba1c
    ]])

    symptom_input_scaled = scaler.transform(symptom_input)

    gi_score = round(float(gi_symptom_model.predict(symptom_input_scaled)[0][0]) * 100, 2)
    cardio_score = round(float(cardio_symptom_model.predict(symptom_input_scaled)[0][0]) * 100, 2)
    metabolic_score = round(float(metabolic_symptom_model.predict(symptom_input_scaled)[0][0]) * 100, 2)

    fused_gi_score, fused_gi_level = combine_risks(visual_score, gi_score)
    composite_score, composite_level = compute_composite_index(
        fused_gi_score, cardio_score, metabolic_score
    )

    explanation_text = generate_explanation(
        predicted_class, visual_score, gi_score, composite_score
    )

    try:
        llm_text = generate_medical_response(
            predicted_class,
            visual_score,
            gi_score,
            composite_score,
            composite_level,
            systolic_bp,
            diastolic_bp,
            fasting_glucose,
            hba1c
        )
    except:
        llm_text = "Clinical consultation unavailable."

    # Save to history
    RISK_HISTORY.append({
        "condition": predicted_class,
        "composite_score": composite_score,
        "risk_level": composite_level
    })

    return render_template(
    'result.html',
    image_path=image_path,
    predicted_condition=predicted_class,
    visual_score=visual_score,
    visual_level=visual_level,
    probabilities=probabilities,
    gi_score=gi_score,
    cardio_score=cardio_score,
    metabolic_score=metabolic_score,
    composite_score=composite_score,
    composite_level=composite_level,
    explanation=explanation_text,
    llm_response=llm_text,

    # 🔹 ADD THESE
    systolic_bp=systolic_bp,
    diastolic_bp=diastolic_bp,
    fasting_glucose=fasting_glucose,
    hba1c=hba1c,
    smoking=smoking,
    family=family,
    alcohol=alcohol
)


if __name__ == "__main__":
    app.run(debug=True)