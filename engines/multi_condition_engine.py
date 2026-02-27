def compute_composite_index(gi_score, cardio_score, metabolic_score):

    composite = (
        0.4 * gi_score +
        0.3 * cardio_score +
        0.3 * metabolic_score
    )

    composite = round(composite, 2)

    if composite >= 75:
        level = "High Overall Health Risk"
    elif composite >= 50:
        level = "Moderate Overall Health Risk"
    else:
        level = "Low Overall Health Risk"

    return composite, level