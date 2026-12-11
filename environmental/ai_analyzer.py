
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors


load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found. Check your .env file."
    )

client = genai.Client(api_key=api_key)


# Models available to your API key
MODELS = [
    "gemini-3.5-flash",
    "gemini-2.5-flash"
]


def generate_environmental_report(data):

    prompt = f"""
You are an environmental analysis assistant.

Analyze the following satellite greenery comparison
and current environmental observations.

DATA:
{data}

Generate a structured environmental report containing:

1. Executive Summary
2. Vegetation Change Analysis
3. Temperature and Heat Context
4. Humidity and Rainfall Analysis
5. Potential Water Management Impact
6. Potential Habitat and Biodiversity Impact
7. Environmental Recommendations
8. Data Limitations

IMPORTANT RULES:

- Use supplied numerical data accurately.
- Explain percentage points versus relative percentage change.
- Do not claim vegetation loss caused temperature changes.
- Current weather is an observation, not historical proof.
- Do not invent carbon sequestration values.
- Do not invent biodiversity or runoff measurements.
- Clearly label potential impacts.
- Mention missing information.

Make the report understandable and technically accurate.
"""

    last_error = None

    for model in MODELS:

        print(f"\nTrying Gemini model: {model}")

        for attempt in range(2):

            try:

                response = client.models.generate_content(
                    model=model,
                    contents=prompt
                )

                if response.text:
                    print(f"Successfully used: {model}")
                    return response.text

                raise RuntimeError(
                    f"{model} returned an empty response."
                )

            except errors.ServerError as e:

                last_error = e

                print(
                    f"Server error with {model}: {e}"
                )

                if attempt == 0:
                    print("Retrying in 3 seconds...")
                    time.sleep(3)

            except errors.ClientError as e:

                last_error = e

                print(
                    f"API request error with {model}: {e}"
                )

                # Try another model if this model is unavailable.
                break

            except Exception as e:

                last_error = e

                print(
                    f"Unexpected error with {model}: {e}"
                )
                break

    raise RuntimeError(
        "All Gemini models failed. Last error: "
        f"{last_error}"
    )
