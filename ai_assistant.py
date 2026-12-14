"""
CARGOMIND - OpenAI Powered Logistics Assistant
Provides explanations, insights and chatbot functionality.
"""

import os
from dotenv import load_dotenv

load_dotenv()

try:
    from openai import OpenAI
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    OPENAI_AVAILABLE = bool(os.getenv("OPENAI_API_KEY"))
except Exception:
    OPENAI_AVAILABLE = False
    client = None


SYSTEM_PROMPT = """You are CARGOMIND AI – an expert logistics and freight forecasting assistant.
You help users understand freight demand predictions, logistics concepts, and shipment insights.
Be professional, clear, and helpful. Keep answers concise but informative.
When explaining predictions, relate the input factors (distance, weight, fuel price, weather, traffic) to the demand.
Always mention that the underlying data is synthetic (generated for educational purposes).
"""


def get_ai_response(user_message: str, context: str = "") -> str:
    """Get response from OpenAI."""

    if not OPENAI_AVAILABLE or client is None:
        return (
            "⚠️ OpenAI API key not configured.\n\n"
            "Please add your `OPENAI_API_KEY` in a `.env` file to enable the AI assistant.\n"
            "You can still use all forecasting and analytics features without it."
        )

    try:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]
        if context:
            messages.append({"role": "system", "content": f"Additional context:\n{context}"})

        messages.append({"role": "user", "content": user_message})

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.6,
            max_tokens=600
        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"Sorry, I encountered an error while contacting OpenAI: {str(e)}"


def explain_prediction(
    origin: str,
    destination: str,
    distance: float,
    weight: float,
    fuel: float,
    weather: str,
    traffic: str,
    prediction: float
) -> str:
    """Generate natural language explanation of a prediction."""

    context = f"""
    Prediction Details:
    - Route: {origin} → {destination}
    - Distance: {distance} km
    - Weight: {weight} tons
    - Fuel Price: ₹{fuel}/litre
    - Weather: {weather}
    - Traffic: {traffic}
    - Predicted Freight Demand: {prediction}
    """

    prompt = (
        "Explain this freight demand prediction in simple terms. "
        "Highlight which factors most likely increased or decreased the demand. "
        "Give 2-3 practical logistics insights."
    )

    return get_ai_response(prompt, context)
