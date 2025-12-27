import os
import streamlit as st

# ⚠️ Fix Python 3.13 protobuf hang
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# -------------------------------
# Streamlit App Config
# -------------------------------
st.set_page_config(
    page_title="🤖 AI Customer Support",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Customer Support Assistant")

# -------------------------------
# Load API Key
# -------------------------------
try:
    os.environ["GOOGLE_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    st.error("❌ Missing GEMINI_API_KEY in .streamlit/secrets.toml")
    st.stop()

# -------------------------------
# Load Vector Database
# -------------------------------
@st.cache_resource
def load_vector_db():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings
    )

if not os.path.exists("./chroma_db"):
    st.error("❌ Vector database not found. Run ingest.py first.")
    st.stop()

db = load_vector_db()

# -------------------------------
# Gemini Model
# -------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0.2
)

# -------------------------------
# PROMPT — VERY IMPORTANT
# -------------------------------
prompt_template = """
You are a professional AI customer support assistant.

Answer the user's question using ONLY the information from the context below.
If the answer is not in the context, say clearly:
"I’m sorry, I couldn’t find that information in our documentation."

Guidelines:
- Be polite and professional
- Be concise and accurate
- Use bullet points if helpful
- Do NOT invent answers

Context:
{context}

Question:
{question}

Answer:
"""

PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

# -------------------------------
# Build Retrieval Chain
# -------------------------------
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=db.as_retriever(search_kwargs={"k": 3}),
    chain_type="stuff",
    chain_type_kwargs={"prompt": PROMPT},
)

# -------------------------------
# Chat UI
# -------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input
if user_input := st.chat_input("Ask about orders, payments, shipping, or returns..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base..."):
            response = qa.invoke(user_input)["result"]
            st.markdown(response)
            st.session_state.messages.append(
                {"role": "assistant", "content": response}
            )
