import ollama

MODEL = "llama3.2:1b"


def ask_llm(messages):
    # Send the prompt to the local model and return its answer
    reply = ollama.chat(
        model=MODEL,
        messages=messages,
        options={"temperature": 0.1, "num_ctx": 2048},      # small context uses less memory
    )
    return reply["message"]["content"]