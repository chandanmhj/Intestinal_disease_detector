import os
from google import genai

def generate_medical_response(predicted_condition,
                              visual_score,
                              gi_score,
                              composite_score,
                              composite_level,
                              systolic_bp,
                              diastolic_bp,
                              fasting_glucose,
                              hba1c):

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found.")

    client = genai.Client(api_key=api_key)

    prompt = f"""
You are a board-certified gastroenterologist.

Patient Assessment:
- GI Condition: {predicted_condition}
- Image Confidence: {visual_score}%
- GI Symptom Risk: {gi_score}%
- Composite Health Risk: {composite_score}%
- Overall Risk Level: {composite_level}
- Blood Pressure: {systolic_bp}/{diastolic_bp} mmHg
- Fasting Glucose: {fasting_glucose} mg/dL
- HbA1c: {hba1c} %

Provide:

Explanation:
<short clinical explanation>

Preventive Measures:
• Bullet 1
• Bullet 2
• Bullet 3

Follow-Up:
<short follow-up advice>

Do not mention AI.
Keep under 170 words.
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text.strip()