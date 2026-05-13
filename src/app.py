import os

os.environ["STREAMLIT_SERVER_FILE_WATCHER_TYPE"] = "none"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


import streamlit as st
from rag import rag_pipeline


# ---------------- CONFIG ----------------

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

# ---------------- CSS (MODERN UI) ----------------
st.markdown("""
<style>

.stApp {
    background-color: #0e1117;
    color: white;
}

/* chat bubbles */
div[data-testid="stChatMessage"] {
    padding: 12px;
    border-radius: 12px;
    margin-bottom: 8px;
}

/* user message */
div[data-testid="stChatMessage"]:has(div[data-testid="chatAvatarIcon-user"]) {
    background-color: #1f2937;
}

/* assistant message */
div[data-testid="stChatMessage"]:has(div[data-testid="chatAvatarIcon-assistant"]) {
    background-color: #111827;
}

/* input box */
.stChatInput {
    position: fixed;
    bottom: 20px;
    width: 60%;
}

/* sidebar */
section[data-testid="stSidebar"] {
    background-color: #0b0f19;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.title("🤖 Local RAG Chatbot")

# ---------------- SESSION MEMORY ----------------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("⚙️ Controls")

    if st.button("🧹 Clear Chat"):
        st.session_state.history = []
        st.rerun()

    st.markdown("### 🧠 Recent Memory")

    for msg in st.session_state.history[-8:]:
        st.write(f"**{msg['role']}**: {msg['content'][:40]}...")

    st.markdown("---")
    st.write(f"📊 Messages: {len(st.session_state.history)}")

# ---------------- CHAT DISPLAY ----------------
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# ---------------- INPUT ----------------
user_input = st.chat_input("Ask me anything...")

if user_input:

    # show user message instantly
    st.chat_message("user").write(user_input)

    # store user message early
    st.session_state.history.append({
        "role": "user",
        "content": user_input
    })

    # get answer
    answer = rag_pipeline(user_input, st.session_state.history)

    # show assistant response
    with st.chat_message("assistant"):
        st.write(answer)

    # store assistant message
    st.session_state.history.append({
        "role": "assistant",
        "content": answer
    })

    # keep memory small
    st.session_state.history = st.session_state.history[-4:]

