import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

np.random.seed(42)

os.makedirs("models", exist_ok=True)

# =====================================
# Synthetic Dataset Generator (9 inputs)
# =====================================

def generate_dataset(samples=8000):

    age = np.random.randint(18, 80, samples)
    smoking = np.random.randint(0, 2, samples)
    alcohol = np.random.randint(0, 2, samples)
    pain = np.random.randint(0, 6, samples)
    family = np.random.randint(0, 2, samples)

    systolic_bp = np.random.randint(100, 180, samples)
    diastolic_bp = np.random.randint(60, 110, samples)

    fasting_glucose = np.random.randint(70, 180, samples)
    hba1c = np.random.uniform(4.5, 9.5, samples)

    X = np.column_stack([
        age,
        smoking,
        alcohol,
        pain,
        family,
        systolic_bp,
        diastolic_bp,
        fasting_glucose,
        hba1c
    ])

    # ============================
    # Risk Formulas (Medically Inspired)
    # ============================

    # GI risk
    gi_risk = (
        0.02 * age +
        0.3 * smoking +
        0.25 * pain +
        0.2 * family +
        0.01 * (fasting_glucose - 100) +
        0.02 * (hba1c - 5)
    ) / 5

    # Cardiovascular risk
    cardio_risk = (
        0.03 * age +
        0.4 * smoking +
        0.25 * alcohol +
        0.02 * (systolic_bp - 120) +
        0.02 * (diastolic_bp - 80) +
        0.2 * family +
        0.03 * (hba1c - 5)
    ) / 6

    # Metabolic risk
    metabolic_risk = (
        0.04 * age +
        0.03 * (fasting_glucose - 90) +
        0.5 * (hba1c - 5) +
        0.2 * family +
        0.1 * alcohol
    ) / 5

    return X, gi_risk, cardio_risk, metabolic_risk


X, gi_y, cardio_y, metabolic_y = generate_dataset()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, "models/symptom_scaler.save")

# =====================================
# MLP Model Builder (9 inputs)
# =====================================

def build_mlp():
    model = models.Sequential([
        layers.Dense(64, activation='relu', input_shape=(9,)),
        layers.Dense(32, activation='relu'),
        layers.Dense(16, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model


def train_model(y, name):

    X_train, X_val, y_train, y_val = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    model = build_mlp()

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=32,
        verbose=1
    )

    model.save(f"models/{name}.keras")
    print(f"{name} saved.")


train_model(gi_y, "symptom_gi_model")
train_model(cardio_y, "symptom_cardio_model")
train_model(metabolic_y, "symptom_metabolic_model")