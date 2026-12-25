import ollama

MODEL = "llama3.2:1b"


def ask_llm(messages):
    # Send the prompt to the local model and return its answer
    reply = ollama.chat(
        model=MODEL,
        messages=messages,
        keep_alive="30m",                                # keep the model in memory between questions
        options={"temperature": 0.0, "num_ctx": 2048, "num_predict": 150},
    )
    return reply["message"]["content"]