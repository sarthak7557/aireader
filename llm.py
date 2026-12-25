import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODELS = ["gemini-4-hydrogen", "gemini-3.7-flash", "gemini-3.6-flash"]      # tried in this order


def ask_llm(messages, photos=()):
    # Send the prompt and any photos to Gemini; if a model is busy, retry once, then try the next one
    contents = [messages[1]["content"]]
    for photo in photos:
        contents.append(types.Part.from_bytes(data=Path(photo["path"]).read_bytes(), mime_type="image/jpeg"))

    config = types.GenerateContentConfig(
        system_instruction=messages[0]["content"],
        temperature=0.0,
        max_output_tokens=2000,                          # may include the model's thinking
    )
    for model in MODELS:
        for _ in range(2):
            try:
                response = client.models.generate_content(model=model, contents=contents, config=config)
                if response.text:
                    return response.text
            except errors.APIError as e:
                if e.code != 429 and e.code < 500:       # not a busy or limit error, so retrying is useless
                    raise
                print(model, "is not available:", e.code)
            time.sleep(2)
    raise RuntimeError("All models are busy or gave an empty answer")