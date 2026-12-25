import httpx
import streamlit as st

API_URL = "http://127.0.0.1:8000/chat/"


def show(role, text, photos):
    # Show one message, with its photos below the text
    with st.chat_message(role):
        st.markdown(text)
        for photo in photos:
            st.image(photo["path"], width=350, caption=f"{photo['file']}, page {photo['page']} (score {photo['score']})")


st.title("AI Reader")

# Keep the old messages, because Streamlit runs this file again on every action
messages = st.session_state.setdefault("messages", [])
for message in messages:
    show(*message)

question = st.chat_input("Ask a question")
if question:
    show("user", question, [])
    photos = []
    with st.spinner("Thinking..."):
        try:
            history = [f"{role}: {text}" for role, text, _ in messages[-6:]]      # the last 3 questions and answers
            response = httpx.post(API_URL, params={"question": question}, json=history, timeout=300)
            response.raise_for_status()
            data = response.json()
            answer = data["answer"]
            photos = data.get("photos", [])
            if isinstance(answer, list):                 # the API may return a list of lines
                answer = "\n\n".join(answer)
            if data.get("sources"):
                answer += "\n\n*Source: " + ", ".join(data["sources"]) + "*"
        except httpx.HTTPError as e:
            answer = f"Error: {e}"

    show("assistant", answer, photos)
    messages += [("user", question, []), ("assistant", answer, photos)]