import os
from dotenv import load_dotenv
from google import genai

# Load environment variables from .env file
load_dotenv()

# Initialize Gemini client using API key from environment
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def chat(conversation_history):
    """
    Send the current conversation history to Gemini and return the response.

    Since the model does not maintain server-side memory between calls,
    the full conversation history is included in each request to preserve context.

    Returns:
    - response_text: generated model output
    - estimated_tokens: approximate token usage for tracking purposes
    """
    # Convert conversation history into the format expected by the Gemini SDK
    contents = []
    for message in conversation_history:
        role = "user" if message["role"] == "user" else "model"
        contents.append({
            "role": role,
            "parts": [{"text": message["content"]}]
        })

    # Generate response using a fast, low-latency model suitable for CLI interaction
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents
    )

    # Extract text output
    response_text = response.text

    # Estimate token usage using a simple heuristic based on word count.
    # This is intentionally approximate and used only for relative metrics.
    estimated_tokens = int(len(response_text.split()) * 1.3)

    return response_text, estimated_tokens