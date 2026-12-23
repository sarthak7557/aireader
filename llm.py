import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODELS = ["gemini-4-hydrogen", "gemini-3.7-flash"]       # the second is used if the first is busy


def ask_llm(messages):
    # Send the prompt to Gemini; if a model is busy, retry once and then try the next one
    config = types.GenerateContentConfig(
        system_instruction=messages[0]["content"],
        temperature=0.0,
        max_output_tokens=2000,                          # may include the model's thinking
    )
    for model in MODELS:
        for _ in range(2):
            try:
                response = client.models.generate_content(
                    model=model, contents=messages[1]["content"], config=config)
                if response.text:
                    return response.text
            except errors.ServerError as e:              # 5xx: Google's side has a problem
                print(model, "is busy:", e.code)
            time.sleep(2)
    raise RuntimeError("All models are busy or gave an empty answer")