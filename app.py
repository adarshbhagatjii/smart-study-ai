import streamlit as st
import os
import uuid
import tempfile
import json
import re
from typing import TypedDict, List


# LangChain / LangGraph
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langgraph.graph import StateGraph, END

try:
    from langchain_pypdf import PyPDFLoader
except ImportError:
  
    from langchain_community.document_loaders.pdf import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS


try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

# PDF Export
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch


st.set_page_config(
    page_title="Smart Study Notes Generator",
    page_icon="📚",
    layout="wide"
)

# -----------------------------
# ENV & VALIDATION
# -----------------------------
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]

if not GROQ_API_KEY:
    st.error("❌ GROQ_API_KEY not found. Please set it in your .env file.")
    st.stop()

# -----------------------------
# LLM
# -----------------------------
@st.cache_resource
def load_llm():
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.4,
        groq_api_key=GROQ_API_KEY
    )

llm = load_llm()

# -----------------------------
# MEMORY — stored in session_state to survive Streamlit re-runs
# -----------------------------
if "chat_history_store" not in st.session_state:
    st.session_state.chat_history_store = {}

def get_session_history(session_id: str) -> ChatMessageHistory:
    if session_id not in st.session_state.chat_history_store:
        st.session_state.chat_history_store[session_id] = ChatMessageHistory()
    return st.session_state.chat_history_store[session_id]

if "chat_session_id" not in st.session_state:
    st.session_state.chat_session_id = str(uuid.uuid4())

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful study assistant. Answer questions clearly and concisely."),
    ("placeholder", "{history}"),
    ("human", "{input}"),
])

chat_chain = RunnableWithMessageHistory(
    chat_prompt | llm,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

# -----------------------------
# EMBEDDINGS
# -----------------------------
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings()

# -----------------------------
# RAG FUNCTION — processes PDF, creates vector store, and returns retriever
# -----------------------------
def process_pdf(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    try:
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
    finally:
        os.remove(tmp_path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    db = FAISS.from_documents(chunks, get_embeddings())
    return db

# -----------------------------
# STATE
# -----------------------------
class StudyState(TypedDict):
    topic: str
    level: str
    context: str
    summary: str
    key_points: str
    quiz: List[dict]

# -----------------------------
# NODES
# -----------------------------

def summarize_node(state: StudyState) -> StudyState:
    prompt = ChatPromptTemplate.from_template(
        """
        Explain the topic at a {level} level.
        Use this context if available:
        {context}
        Topic: {topic}
        """
    )
    res = (prompt | llm).invoke(state)
    return {**state, "summary": res.content}


def keypoints_node(state: StudyState) -> StudyState:
    prompt = ChatPromptTemplate.from_template(
        "Convert this into clean bullet notes:\n{summary}"
    )
    res = (prompt | llm).invoke(state)
    return {**state, "key_points": res.content}


def quiz_node(state: StudyState) -> StudyState:
    prompt = ChatPromptTemplate.from_template(
        """
        Create 5 MCQs from the notes below.

        {key_points}

        Return ONLY a valid JSON array. No markdown, no explanation. Format:
        [
          {{
            "question": "...",
            "options": ["A. ...", "B. ...", "C. ...", "D. ..."],
            "answer": "A. ..."
          }}
        ]
        """
    )

    res = (prompt | llm).invoke(state)

    # Strip markdown fences before parsing JSON
    raw = res.content.strip()
    raw = re.sub(r"^```(?:json)?", "", raw).strip()
    raw = re.sub(r"```$", "", raw).strip()

    try:
        quiz = json.loads(raw)
        if not isinstance(quiz, list):
            raise ValueError("Expected a JSON list")
    except Exception as e:
        st.warning(f"⚠️ Quiz parsing failed: {e}")
        print("Raw quiz response:", raw)
        quiz = []

    return {**state, "quiz": quiz}


# -----------------------------
@st.cache_resource
def build_graph():
    builder = StateGraph(StudyState)

    builder.add_node("summarize_step", summarize_node)   # FIX: was "summarizer" (fine) but "quiz" clashed
    builder.add_node("notes_step", keypoints_node)        # FIX: was "notes" — safe but renamed for clarity
    builder.add_node("quiz_step", quiz_node)              # FIX: was "quiz" — CLASHED with state key quiz

    builder.set_entry_point("summarize_step")

    builder.add_edge("summarize_step", "notes_step")
    builder.add_edge("notes_step", "quiz_step")
    builder.add_edge("quiz_step", END)

    return builder.compile()

graph = build_graph()

# -----------------------------
# PDF EXPORT FUNCTION
# -----------------------------
def generate_pdf(text: str) -> bytes:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp_path = tmp.name

    try:
        doc = SimpleDocTemplate(tmp_path)
        styles = getSampleStyleSheet()
        content = []

        for line in text.split("\n"):
            if line.strip():
                content.append(Paragraph(line.strip(), styles["Normal"]))
                content.append(Spacer(1, 0.1 * inch))

        doc.build(content)

        with open(tmp_path, "rb") as f:
            pdf_bytes = f.read()
    finally:
        os.remove(tmp_path)

    return pdf_bytes

# -----------------------------
# UI
# -----------------------------
st.title("📚 Smart Study AI")

level = st.selectbox("Select Difficulty", ["Beginner", "Intermediate", "Advanced"])
uploaded_file = st.file_uploader("Upload PDF (Optional)", type=["pdf"])
topic = st.text_area("Enter Topic")

retriever = None
context = ""

if uploaded_file:
    with st.spinner("Processing PDF..."):
        db = process_pdf(uploaded_file)
        retriever = db.as_retriever()
    st.success("✅ PDF processed successfully!")

# -----------------------------
# GENERATE
# -----------------------------
if st.button("Generate"):
    if not topic and not uploaded_file:
        st.error("Please enter a topic or upload a PDF.")
    else:
        if retriever and topic:
            docs = retriever.invoke(topic)
            context = " ".join([d.page_content for d in docs])
        elif retriever and not topic:
            topic = "the uploaded document"
            docs = retriever.invoke("main topic")
            context = " ".join([d.page_content for d in docs])

        with st.spinner("🤖 Generating summary, notes, and quiz..."):
            result = graph.invoke({
                "topic": topic,
                "level": level,
                "context": context,
                "summary": "",
                "key_points": "",
                "quiz": [],
            })

        st.session_state.result = result
        st.session_state.quiz_answers = {}  # Reset answers on new generation

# -----------------------------
# OUTPUT
# -----------------------------
if "result" in st.session_state:
    res = st.session_state.result

    st.subheader("📖 Summary")
    st.write(res["summary"])

    st.subheader("📝 Notes")
    st.write(res["key_points"])

    # QUIZ — answers stored in session_state to survive re-runs
    st.subheader("🎯 Quiz")

    if not res["quiz"]:
        st.info("No quiz questions were generated. Try again or rephrase your topic.")
    else:
        if "quiz_answers" not in st.session_state:
            st.session_state.quiz_answers = {}

        for i, q in enumerate(res["quiz"]):
            st.write(f"**Q{i+1}: {q.get('question', 'N/A')}**")
            options = q.get("options", [])

            selected = st.radio(
                f"Select Answer for Q{i+1}",
                options,
                key=f"quiz_q_{i}",
                index=None,
                label_visibility="collapsed"
            )

            if selected is not None:
                st.session_state.quiz_answers[i] = selected

        if st.button("Submit Quiz"):
            score = 0
            for i, q in enumerate(res["quiz"]):
                user_ans = st.session_state.quiz_answers.get(i)
                correct = q.get("answer")
                if user_ans == correct:
                    score += 1
                    st.success(f"Q{i+1}: ✅ Correct!")
                else:
                    st.error(f"Q{i+1}: ❌ Wrong. Correct answer: {correct}")

            st.write(f"### 🏆 Final Score: {score}/{len(res['quiz'])}")

    # CHATBOT
    st.subheader("💬 Ask Doubts")

    history = get_session_history(st.session_state.chat_session_id)
    for msg in history.messages:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.write(msg.content)

    user_query = st.chat_input("Ask anything about the topic...")

    if user_query:
        with st.chat_message("user"):
            st.write(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = chat_chain.invoke(
                    {"input": user_query},
                    config={"configurable": {"session_id": st.session_state.chat_session_id}}
                )
            st.write(response.content)

    # PDF DOWNLOAD
    st.subheader("📥 Export Notes")
    text = f"Summary:\n{res['summary']}\n\nNotes:\n{res['key_points']}"
    pdf_bytes = generate_pdf(text)

    st.download_button(
        label="⬇️ Download Notes as PDF",
        data=pdf_bytes,
        file_name="study_notes.pdf",
        mime="application/pdf"
    )
