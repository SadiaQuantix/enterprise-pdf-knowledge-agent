# 📚 Enterprise PDF Knowledge Agent

An AI-powered document intelligence application that lets users upload PDF documents and ask natural-language questions using Retrieval-Augmented Generation (RAG).

**Live Demo:** [Open Application](https://enterprise-pdf-knowledge-agent-3c8xj9ezkwyefcnx7jecai.streamlit.app/) | **GitHub Repository:** [View Source Code](https://github.com/SadiaQuantix/enterprise-pdf-knowledge-agent)

## 🎬 Demo Video

Watch the project walkthrough and see the PDF upload, document question-answering, and source-citation workflow in action:

[▶️ Watch the Enterprise PDF Knowledge Agent Demo on LinkedIn](https://www.linkedin.com/feed/update/urn:li:activity:7540285389757026306/)

## 🖼️ Application Screenshots

### 1. Application Interface
![Enterprise PDF Knowledge Agent interface](assets/screenshots/Screenshot%202026-12-16%20160312.png)

### 2. PDF Upload and Ingestion
![PDF upload and successful ingestion](assets/screenshots/Screenshot%202026-12-20%20105533.png)

### 3. AI-Generated Answer
![AI-generated answer](assets/screenshots/Screenshot%202026-12-20%20105731.png)

### 4. Retrieved Sources and Similarity Scores
![Retrieved sources, page numbers, and similarity scores](assets/screenshots/Screenshot%202026-12-20%20105754.png)





## ✨ Features

- PDF document upload and text extraction
- Intelligent text chunking
- Semantic embeddings using Sentence Transformers
- FAISS vector similarity search
- Retrieval-Augmented Generation (RAG)
- Context-aware question answering
- Document-specific and all-document search
- Source citations with document names and page numbers
- Similarity scores for retrieved passages
- Duplicate document detection
- Persistent local vector storage
- FastAPI REST API
- Interactive Streamlit frontend
- Automated test suite

## 🏗️ Architecture

**Local architecture:**

User → Streamlit Frontend → FastAPI → RAG Pipeline

**Cloud architecture:**

User → Streamlit Cloud → Direct RAG Pipeline

The RAG pipeline processes documents, generates embeddings, retrieves relevant chunks using FAISS, and sends contextual information to the Groq language model to generate answers with source citations.

## 🛠️ Technology Stack

| Technology            | Purpose                                   |
| --------------------- | ----------------------------------------- |
| Python                | Core programming                          |
| PyMuPDF               | PDF text extraction                       |
| Sentence Transformers | Semantic embeddings                       |
| FAISS                 | Vector similarity search                  |
| Groq                  | LLM inference                             |
| FastAPI               | Backend REST API                          |
| Streamlit             | Interactive frontend and cloud deployment |
| Pydantic              | Data validation                           |
| Pytest                | Automated testing                         |

## 📂 Project Structure

```text
enterprise-pdf-knowledge-agent/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── vector_store/
│
├── src/
│   ├── api/
│   │   └── main.py
│   ├── frontend/
│   │   └── app.py
│   ├── generation/
│   │   ├── llm.py
│   │   ├── prompt.py
│   │   └── rag_pipeline.py
│   ├── ingestion/
│   │   ├── embeddings.py
│   │   ├── pdf_loader.py
│   │   ├── pipeline.py
│   │   └── text_splitter.py
│   └── retrieval/
│       ├── retriever.py
│       └── vector_store.py
│
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/SadiaQuantix/enterprise-pdf-knowledge-agent.git
cd enterprise-pdf-knowledge-agent
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Groq API Key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Never commit API keys or secrets to GitHub.

### 5. Start FastAPI

```bash
python -m uvicorn src.api.main:app --reload
```

### 6. Start Streamlit

Open another terminal:

```bash
streamlit run src/frontend/app.py
```

Open the local URL displayed by Streamlit.

FastAPI interactive documentation:

```text
http://127.0.0.1:8000/docs
```

## ☁️ Cloud Deployment

The Streamlit application is deployed using Streamlit Community Cloud.

**Live Application:**

[https://enterprise-pdf-knowledge-agent-3c8xj9ezkwyefcnx7jecai.streamlit.app/](https://enterprise-pdf-knowledge-agent-3c8xj9ezkwyefcnx7jecai.streamlit.app/)

Cloud configuration uses Streamlit Secrets:

```toml
RAG_MODE = "direct"
GROQ_API_KEY = "your_groq_api_key"
```

The API key must be stored securely in Streamlit Secrets, never in source code.

**Note:** Cloud-hosted files and vector indexes may be temporary and can be lost when the application restarts. Local vector storage is separate from cloud storage.

## 🔌 API Endpoints

| Method | Endpoint  | Description                   |
| ------ | --------- | ----------------------------- |
| GET    | `/`       | API information               |
| GET    | `/health` | Health check                  |
| POST   | `/ingest` | Upload and process PDF        |
| POST   | `/ask`    | Ask questions about documents |

## 🧪 Testing

Run the automated test suite:

```bash
python -m pytest tests -q
```

**Latest verified result: 37 tests passed.**

The test suite covers PDF loading, embeddings, text splitting, vector storage, retrieval, prompt generation, LLM integration, and RAG pipeline behavior.

## 🔒 Important Notes

- PDF files only.
- Local API upload limit: 10 MB.
- Password-protected PDFs are not supported.
- Duplicate documents are rejected.
- Groq API access requires an API key.
- Cloud storage is not guaranteed to persist across restarts.

## 📌 Project Status

- Core RAG pipeline implemented.
- FastAPI backend implemented and tested.
- Streamlit frontend implemented and tested.
- Semantic retrieval and source citations verified.
- 37 automated tests passed.
- Public GitHub repository available.
- Streamlit Cloud deployment successful.
- Live PDF ingestion and question-answering verified.

## 👩‍💻 Author

**SadiaQuantix**

AI/ML Engineering Projects

---

*Built as a practical AI/ML engineering project to explore document intelligence, semantic retrieval, and Generative AI.*
