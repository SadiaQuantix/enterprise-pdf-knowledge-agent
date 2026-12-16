# Enterprise PDF Knowledge Agent

An AI-powered document intelligence system that enables users to upload PDF documents and ask natural-language questions using Retrieval-Augmented Generation (RAG).

Built with Python, Sentence Transformers, FAISS, Groq, FastAPI, and Streamlit.

## Features

- PDF document ingestion and text extraction
- Intelligent text chunking
- Semantic embeddings using Sentence Transformers
- FAISS vector similarity search
- Retrieval-Augmented Generation (RAG)
- Context-aware question answering
- Document-specific and all-document search
- Source citations with page numbers
- Duplicate document detection
- Persistent vector storage
- REST API with FastAPI
- Interactive Streamlit frontend
- PDF validation and 10 MB upload limit
- Automated test suite

## Architecture

```text
                 User
                  |
                  v
          Streamlit Frontend
                  |
                  v
               FastAPI
                  |
                  v
             RAG Pipeline
                  |
          +-------+-------+
          |               |
          v               v
     PDF Ingestion    Question Input
          |               |
          v               v
    Text Extraction  Embedding Model
          |               |
          v               v
     Text Chunking   FAISS Retrieval
          |               |
          v               v
      Embeddings     Relevant Chunks
          |               |
          v               v
        FAISS ------> Prompt Builder
                          |
                          v
                       Groq LLM
                          |
                          v
                      AI Answer
                          |
                          v
                   Source Citations
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| PyMuPDF | PDF text extraction |
| Sentence Transformers | Semantic embeddings |
| FAISS | Vector similarity search |
| Groq | LLM inference |
| FastAPI | Backend REST API |
| Streamlit | Interactive frontend |
| Pydantic | Request validation |
| Pytest | Automated testing |

## Project Structure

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
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/SadiaQuantix/enterprise-pdf-knowledge-agent.git
cd enterprise-pdf-knowledge-agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows CMD:

```cmd
venv\Scripts\activate.bat
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Groq API key

In Windows CMD:

```cmd
set GROQ_API_KEY=your_groq_api_key
```

Get your API key from [Groq Console](https://console.groq.com/).

Keep your API key private. Never commit it to GitHub.

## Running the Application

Start the FastAPI backend:

```bash
python -m uvicorn src.api.main:app --reload
```

Open a second terminal, activate the same virtual environment, and start Streamlit:

```bash
streamlit run src/frontend/app.py
```

Open the local URL displayed by Streamlit.

FastAPI interactive documentation:

http://127.0.0.1:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health check |
| POST | `/ingest` | Upload and process PDF |
| POST | `/ask` | Ask questions about documents |

### Example Question Request

```json
{
  "question": "What does this document explain?",
  "top_k": 3,
  "source": "sample.pdf"
}
```

The `source` field is optional. Use `null` to search across all ingested documents.

## Testing

Run the complete automated test suite:

```bash
python -m pytest tests -v
```

**Latest verified result: 37 tests passed.**

Tests cover embeddings, PDF loading, text splitting, vector storage, retrieval, prompt generation, LLM integration, and RAG ingestion and pipeline behavior.

## Upload Constraints

- PDF files only.
- Maximum upload size: 10 MB.
- Password-protected PDFs are not supported.
- Duplicate documents are rejected.
- Embeddings and metadata are persisted locally.

## Current Project Status

Core RAG engine, API backend, Streamlit frontend, document persistence, and automated tests are implemented and tested.

GitHub publishing is complete. Cloud deployment is the next step.

## Future Improvements

- Cloud deployment
- User authentication and access control
- Multi-user document management
- Improved document processing
- Advanced retrieval strategies
- Production monitoring and logging

## Author

**SadiaQuantix**

AI/ML Engineering Projects
