# 📚 Smart Study AI

An AI-powered study assistant built with **Streamlit**, **LangGraph**, and **Groq (LLaMA 3.3 70B)**. Upload a PDF or enter any topic to instantly get a summary, bullet-point notes, a quiz, and an interactive chatbot — all exportable as a PDF.

---
## 📌 Live Demo

🔗 **Live Demo:** [smart-study-ai](https://smart-study-gen-ai.streamlit.app/)

---

## 🚀 Features

| Feature | Description |
|--------|-------------|
| 📖 **AI Summary** | Generates a topic explanation at Beginner / Intermediate / Advanced level |
| 📝 **Smart Notes** | Converts the summary into clean bullet-point notes |
| 🎯 **Auto Quiz** | Creates 5 MCQs with instant scoring |
| 📄 **PDF Upload (RAG)** | Upload your own PDF — the app retrieves relevant context using FAISS vector search |
| 💬 **Doubt Chatbot** | Ask follow-up questions with persistent conversation memory |
| ⬇️ **PDF Export** | Download your summary and notes as a PDF |

---

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **LLM**: Groq API — LLaMA 3.3 70B Versatile
- **Orchestration**: LangGraph (StateGraph pipeline)
- **Memory**: LangChain `RunnableWithMessageHistory` + `ChatMessageHistory`
- **RAG**: FAISS vector store + HuggingFace Embeddings
- **PDF Loader**: `langchain-pypdf`
- **PDF Export**: ReportLab
- **Env Management**: python-dotenv

---

## 📁 Project Structure

```
smart-study-ai/
│
├── app.py               # Main Streamlit application
├── requirements.txt     # Python dependencies
├── .env                 # API keys (not committed)
└── README.md            # This file
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/smart-study-ai.git
cd smart-study-ai
```

### 2. Create and activate a conda environment

```bash
conda create -n lgenv python=3.10
conda activate lgenv
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up your API key

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_api_key_here
```

Get your free Groq API key at [console.groq.com](https://console.groq.com).

### 5. Run the app

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## 🧠 How It Works

The app uses a **LangGraph StateGraph pipeline** with three sequential nodes:

```
[summarize_step] → [notes_step] → [quiz_step]
```

1. **summarize_step** — Takes the topic + difficulty level + optional RAG context and generates a full explanation.
2. **notes_step** — Converts the summary into structured bullet-point notes.
3. **quiz_step** — Generates 5 MCQs in JSON format from the notes.

The chatbot runs independently using `RunnableWithMessageHistory`, keeping conversation history alive in `st.session_state` across Streamlit re-runs.

---

## 📦 Requirements

See [`requirements.txt`](requirements.txt). Key packages:

```
streamlit>=1.32.0
langchain>=0.3.0
langchain-groq>=0.2.0
langchain-huggingface>=0.1.0
langchain-pypdf
langgraph>=0.2.0
faiss-cpu>=1.8.0
sentence-transformers>=3.0.0
reportlab>=4.0.0
python-dotenv>=1.0.0
```

> **Note:** `torch` is installed as a CPU build by default. For GPU support, install PyTorch separately from [pytorch.org](https://pytorch.org/get-started/locally/) before running `pip install -r requirements.txt`.

---

## 📸 App Flow

```
User enters topic / uploads PDF
        ↓
  [LangGraph Pipeline]
  summarize_step → notes_step → quiz_step
        ↓
  Results stored in st.session_state
        ↓
  Display: Summary | Notes | Quiz | Chatbot | PDF Download
```

---

## 🔒 Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | ✅ Yes | Your Groq API key from console.groq.com |



---

## 👨‍💻 Author

**Adarsh Bhagat**
🚀 Software Engineer | MERN Stack Developer | AI/ML Enthusiast

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you'd like to change.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
