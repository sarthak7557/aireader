import httpx
import streamlit as st

API_URL = "http://127.0.0.1:8000/chat/"

st.title("AI Reader")

# Keep the old messages, because Streamlit runs this file again on every action
if "messages" not in st.session_state:
    st.session_state.messages = []

for role, text in st.session_state.messages:
    st.chat_message(role).markdown(text)

question = st.chat_input("Ask a question")
if question:
    st.chat_message("user").markdown(question)

    with st.spinner("Thinking..."):
        try:
            response = httpx.post(API_URL, params={"question": question}, timeout=300)
            response.raise_for_status()
            data = response.json()
            answer = data["answer"]
            if isinstance(answer, list):                 # the API may return a list of lines
                answer = "\n\n".join(answer)
            if data.get("sources"):
                answer += "\n\n*Source: " + ", ".join(data["sources"]) + "*"
        except httpx.HTTPError as e:
            answer = f"Error: {e}"

    st.chat_message("assistant").markdown(answer)
    st.session_state.messages += [("user", question), ("assistant", answer)]