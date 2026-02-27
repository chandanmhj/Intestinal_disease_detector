import numpy as np

def generate_risk_report(probabilities, class_names):

    predicted_index = np.argmax(probabilities)
    predicted_class = class_names[predicted_index]
    confidence = float(probabilities[predicted_index])

    visual_risk_score = round(confidence * 100, 2)

    if visual_risk_score >= 75:
        risk_level = "High Risk"
    elif visual_risk_score >= 45:
        risk_level = "Moderate Risk"
    else:
        risk_level = "Low Risk"

    return {
        "Predicted Condition": predicted_class,
        "Visual Confidence (%)": visual_risk_score,
        "Risk Level": risk_level,
        "Top Probability Distribution": {
            class_names[i]: round(float(probabilities[i]) * 100, 2)
            for i in range(len(class_names))
        }
    }