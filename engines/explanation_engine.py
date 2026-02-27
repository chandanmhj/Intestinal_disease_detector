def generate_explanation(predicted_condition, visual_score, gi_score, composite_score):

    explanation = f"The system identified {predicted_condition} "

    if visual_score > 85:
        explanation += "with strong visual confidence. "
    elif visual_score > 65:
        explanation += "with moderate visual confidence. "
    else:
        explanation += "with lower visual certainty. "

    if gi_score > 70:
        explanation += "Symptom-based gastrointestinal risk factors significantly increase overall risk. "
    elif gi_score > 50:
        explanation += "Symptom inputs moderately contribute to the gastrointestinal risk estimate. "
    else:
        explanation += "Structured symptom inputs indicate relatively lower contributing gastrointestinal risk. "

    explanation += f"The combined multi-condition assessment results in a composite health risk score of {composite_score}%."

    return explanation