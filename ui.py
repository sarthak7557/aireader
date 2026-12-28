import httpx
import streamlit as st

api = httpx.Client(base_url="http://127.0.0.1:8000", timeout=1800)
messages = st.session_state.setdefault("messages", [])
st.title("AI Reader")

with st.sidebar.form("upload", clear_on_submit=True):
    file = st.file_uploader("Add any file")
    if st.form_submit_button("Upload") and file:
        with st.spinner("Reading the file..."):
            reply = api.post("/files/", files={"file": (file.name, file.getvalue())})
        if reply.is_success:
            st.session_state["file"] = reply.json()["name"]
        else:
            st.error(reply.json().get("detail"))

names = ["All files"] + [f["name"] for f in api.get("/files/").json()]
chosen = st.sidebar.selectbox("Ask about", names, key="file")


def show(question, data):
    # Show one question with its answer, its source and the page
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        st.write(data["answer"])
        st.caption("Source: " + "; ".join(data["sources"]))
        if data["picture"]:
            st.image(api.get(data["picture"]).content, width=500)


for message in messages:
    show(*message)

if question := st.chat_input("Ask a question"):
    params = {"question": question, "last_question": messages[-1][0] if messages else ""}
    if chosen != "All files":
        params["file_name"] = chosen
    with st.spinner("Thinking..."):
        reply = api.post("/chat/", params=params)
    data = reply.json() if reply.is_success else {"answer": f"Error: {reply.text}", "sources": [], "picture": None}
    messages.append((question, data))
    show(question, data)