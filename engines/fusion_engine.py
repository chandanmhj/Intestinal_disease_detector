def combine_risks(visual_score, symptom_score):
    """
    Adaptive multimodal fusion.
    Visual confidence dynamically influences weight.
    """

    # Normalize
    visual_weight = visual_score / 100

    # Dynamic weighting
    if visual_weight > 0.85:
        alpha = 0.75
    elif visual_weight > 0.70:
        alpha = 0.65
    else:
        alpha = 0.55

    final_score = alpha * visual_score + (1 - alpha) * symptom_score
    final_score = round(final_score, 2)

    if final_score >= 75:
        risk_level = "High Risk"
    elif final_score >= 50:
        risk_level = "Moderate Risk"
    else:
        risk_level = "Low Risk"

    return final_score, risk_level