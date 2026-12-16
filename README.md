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
    PDF Ingestion     Question Input
          |               |
          v               v
    Text Extraction   Embedding Model
          |               |
          v               v
     Text Chunking    FAISS Retrieval
          |               |
          v               v
    Embeddings        Relevant Chunks
          |               |
          v               v
       FAISS --------> Prompt Builder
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
│   │
│   ├── frontend/
│   │   └── app.py
│   │
│   ├── generation/
│   │   ├── llm.py
│   │   ├── prompt.py
│   │   └── rag_pipeline.py
│   │
│   ├── ingestion/
│   │   ├── embeddings.py
│   │   ├── pdf_loader.py
│   │   ├── pipeline.py
│   │   └── text_splitter.py
│   │
│   └── retrieval/
│       ├── retriever.py
│       └── vector_store.py
│
├── tests/
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd enterprise-pdf-knowledge-agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Groq API key

Set your Groq API key in Windows CMD:

```cmd
set GROQ_API_KEY=your_groq_api_key
```

Get an API key from [Groq Console](https://console.groq.com/).

Keep your API key private. Never commit it to GitHub.

## Running the Application

Start the FastAPI backend:

```bash
python -m uvicorn src.api.main:app --reload
```

Start the Streamlit frontend in a second terminal:

```bash
streamlit run src/frontend/app.py
```

Open the application using the local URL displayed by Streamlit.

FastAPI interactive documentation:

```text
http://127.0.0.1:8000/docs
```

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

The `source` field is optional. Omit it or set it to `null` to search across all ingested documents.

## Testing

Run the complete automated test suite:

```bash
python -m pytest tests -v
```

**Latest verified test result: 37 passed.**

The test suite covers embeddings, PDF loading, text splitting, vector storage, retrieval, prompt generation, LLM integration, and RAG ingestion and pipeline behavior.

## Upload Constraints

- PDF files only.
- Maximum upload size: 10 MB.
- Password-protected PDFs are not supported.
- Duplicate documents are rejected.
- Document embeddings and metadata are persisted locally.

## Current Project Status

Core RAG engine, API backend, Streamlit frontend, document persistence, and automated tests are implemented and tested.

GitHub publishing and cloud deployment are the next steps.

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

