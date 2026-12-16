
import os
import sys
import tempfile
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv


# Resolve project root and fix Python imports
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


load_dotenv(PROJECT_ROOT / ".env")

st.set_page_config(
    page_title="Enterprise PDF Knowledge Agent",
    page_icon="📚",
    layout="wide"
)


def get_setting(name, default=None):
    value = os.getenv(name)

    if value:
        return value

    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


RAG_MODE = str(get_setting("RAG_MODE", "api")).lower()

API_BASE_URL = get_setting(
    "API_BASE_URL",
    "http://127.0.0.1:8000"
)

MAX_FILE_SIZE = 10 * 1024 * 1024


# Load Groq API key
groq_key = get_setting("GROQ_API_KEY")

if groq_key:
    os.environ["GROQ_API_KEY"] = str(groq_key)


@st.cache_resource
def get_rag_pipeline():
    from src.generation.rag_pipeline import RAGPipeline
    return RAGPipeline()


def check_api():
    try:
        response = requests.get(
            f"{API_BASE_URL}/health",
            timeout=5
        )
        response.raise_for_status()
        return True
    except requests.RequestException:
        return False


def upload_pdf_api(uploaded_file):
    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            "application/pdf"
        )
    }

    response = requests.post(
        f"{API_BASE_URL}/ingest",
        files=files,
        timeout=180
    )

    if response.status_code == 200:
        return response.json()

    try:
        error = response.json().get("detail", response.text)
    except ValueError:
        error = response.text

    raise ValueError(error)


def upload_pdf_direct(uploaded_file):
    rag = get_rag_pipeline()

    safe_filename = Path(uploaded_file.name).name

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir) / safe_filename

        temp_path.write_bytes(uploaded_file.getvalue())

        chunks_count = rag.ingest_pdf(str(temp_path))

    return {
        "message": "PDF ingested successfully.",
        "filename": safe_filename,
        "chunks_created": chunks_count
    }


def ask_api(question, source, top_k):
    response = requests.post(
        f"{API_BASE_URL}/ask",
        json={
            "question": question,
            "top_k": top_k,
            "source": source if source else None
        },
        timeout=180
    )

    if response.status_code == 200:
        return response.json()

    try:
        error = response.json().get("detail", response.text)
    except ValueError:
        error = response.text

    raise ValueError(error)


def ask_direct(question, source, top_k):
    rag = get_rag_pipeline()

    return rag.ask(
        question=question,
        top_k=top_k,
        source=source if source else None
    )


# Header
st.title("📚 Enterprise PDF Knowledge Agent")

st.markdown(
    "Upload your PDF documents and ask questions using "
    "AI-powered Retrieval-Augmented Generation (RAG)."
)

st.divider()


# Connection status
if RAG_MODE == "direct":
    try:
        get_rag_pipeline()
        app_online = True
        st.success("RAG Engine: Connected")

    except Exception as error:
        app_online = False
        st.error(f"RAG Engine initialization failed: {error}")

else:
    app_online = check_api()

    if app_online:
        st.success("API Status: Connected")
    else:
        st.error(
            "API is not running. Start FastAPI before using this application."
        )


# Session state
if "uploaded_sources" not in st.session_state:
    st.session_state.uploaded_sources = []

if "selected_source" not in st.session_state:
    st.session_state.selected_source = ""


# Main layout
upload_tab, ask_tab = st.tabs(
    ["📄 Upload Document", "💬 Ask Questions"]
)


# Upload section
with upload_tab:

    st.subheader("Upload a PDF Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Maximum supported file size: 10 MB."
    )

    if uploaded_file:

        st.info(
            f"Selected: {uploaded_file.name} "
            f"({uploaded_file.size / (1024 * 1024):.2f} MB)"
        )

        if uploaded_file.size > MAX_FILE_SIZE:
            st.error("PDF file exceeds the 10 MB size limit.")

        elif st.button(
            "Upload and Process PDF",
            type="primary",
            disabled=not app_online
        ):

            try:
                with st.spinner(
                    "Processing PDF and generating embeddings..."
                ):
                    if RAG_MODE == "direct":
                        result = upload_pdf_direct(uploaded_file)
                    else:
                        result = upload_pdf_api(uploaded_file)

                st.success(result["message"])

                st.write(f"**Filename:** {result['filename']}")
                st.write(
                    f"**Chunks created:** {result['chunks_created']}"
                )

                if result["filename"] not in st.session_state.uploaded_sources:
                    st.session_state.uploaded_sources.append(
                        result["filename"]
                    )

                st.session_state.selected_source = result["filename"]

            except Exception as error:
                st.error(f"Upload failed: {error}")


# Question answering section
with ask_tab:

    st.subheader("Ask Questions About Your Documents")

    source_options = (
        ["All documents"] + st.session_state.uploaded_sources
    )

    selected_source = st.selectbox(
        "Select document",
        options=source_options,
        index=(
            source_options.index(st.session_state.selected_source)
            if st.session_state.selected_source in source_options
            else 0
        )
    )

    question = st.text_area(
        "Enter your question",
        placeholder="What does this document explain?",
        height=100
    )

    top_k = st.slider(
        "Number of relevant chunks",
        min_value=1,
        max_value=10,
        value=3
    )

    if st.button(
        "Generate Answer",
        type="primary",
        disabled=not app_online
    ):

        if not question.strip():
            st.warning("Please enter a question.")

        else:

            source = (
                None if selected_source == "All documents"
                else selected_source
            )

            try:
                with st.spinner(
                    "Searching documents and generating answer..."
                ):
                    if RAG_MODE == "direct":
                        result = ask_direct(
                            question,
                            source,
                            top_k
                        )
                    else:
                        result = ask_api(
                            question,
                            source,
                            top_k
                        )

                st.subheader("AI Answer")
                st.markdown(result["answer"])

                st.divider()
                st.subheader("Sources")

                if result["sources"]:

                    for index, item in enumerate(
                        result["sources"],
                        start=1
                    ):

                        with st.expander(f"Source {index}"):

                            st.write(
                                f"**Document:** {item['source']}"
                            )

                            st.write(
                                f"**Page:** {item['page']}"
                            )

                            st.write(
                                f"**Similarity Score:** "
                                f"{item['score']:.4f}"
                            )

                else:
                    st.info("No document sources were found.")

            except Exception as error:
                st.error(f"Question answering failed: {error}")


st.divider()

st.caption(
    "Enterprise PDF Knowledge Agent | "
    "Powered by FastAPI, Streamlit, FAISS and RAG"
)
