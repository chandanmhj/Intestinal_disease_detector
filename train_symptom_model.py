import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

np.random.seed(42)

num_samples = 5000

age = np.random.randint(18, 80, num_samples)
smoking = np.random.randint(0, 2, num_samples)
alcohol = np.random.randint(0, 2, num_samples)
pain = np.random.randint(0, 6, num_samples)
family = np.random.randint(0, 2, num_samples)

# Updated risk logic without bleeding
risk_score = (
    (age > 50) * 1.2 +
    smoking * 1.5 +
    alcohol * 1.0 +
    pain * 0.8 +
    family * 1.5
)

labels = (risk_score > 3.5).astype(int)

X = np.column_stack([age, smoking, alcohol, pain, family])
y = labels

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

joblib.dump(scaler, "symptom_scaler.save")

model = models.Sequential([
    layers.Dense(32, activation='relu', input_shape=(5,)),
    layers.Dense(16, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_data=(X_test, y_test)
)

model.save("symptom_model.keras")
print("Updated symptom model saved.")