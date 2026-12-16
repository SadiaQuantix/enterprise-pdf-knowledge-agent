
import requests
import streamlit as st


API_BASE_URL = "http://127.0.0.1:8000"


st.set_page_config(
    page_title="Enterprise PDF Knowledge Agent",
    page_icon="📚",
    layout="wide"
)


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


def upload_pdf(uploaded_file):
    try:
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
            return response.json(), None

        try:
            error = response.json().get("detail", response.text)
        except ValueError:
            error = response.text

        return None, error

    except requests.RequestException as error:
        return None, str(error)


def ask_question(question, source, top_k):
    payload = {
        "question": question,
        "top_k": top_k,
        "source": source if source else None
    }

    try:
        response = requests.post(
            f"{API_BASE_URL}/ask",
            json=payload,
            timeout=180
        )

        if response.status_code == 200:
            return response.json(), None

        try:
            error = response.json().get("detail", response.text)
        except ValueError:
            error = response.text

        return None, error

    except requests.RequestException as error:
        return None, str(error)


# Header
st.title("📚 Enterprise PDF Knowledge Agent")

st.markdown(
    "Upload your PDF documents and ask questions using "
    "AI-powered Retrieval-Augmented Generation (RAG)."
)

st.divider()


# API status
api_online = check_api()

if api_online:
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

        if st.button(
            "Upload and Process PDF",
            type="primary",
            disabled=not api_online
        ):

            with st.spinner("Processing PDF and generating embeddings..."):

                result, error = upload_pdf(uploaded_file)

            if error:
                st.error(f"Upload failed: {error}")

            else:
                st.success(result["message"])

                st.write(
                    f"**Filename:** {result['filename']}"
                )

                st.write(
                    f"**Chunks created:** {result['chunks_created']}"
                )

                if result["filename"] not in st.session_state.uploaded_sources:
                    st.session_state.uploaded_sources.append(
                        result["filename"]
                    )

                st.session_state.selected_source = result["filename"]


# Question answering section
with ask_tab:

    st.subheader("Ask Questions About Your Documents")

    source_options = ["All documents"] + st.session_state.uploaded_sources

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
        disabled=not api_online
    ):

        if not question.strip():
            st.warning("Please enter a question.")

        else:

            source = (
                None if selected_source == "All documents"
                else selected_source
            )

            with st.spinner("Searching documents and generating answer..."):

                result, error = ask_question(
                    question,
                    source,
                    top_k
                )

            if error:
                st.error(f"Question answering failed: {error}")

            else:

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


st.divider()

st.caption(
    "Enterprise PDF Knowledge Agent | "
    "Powered by FastAPI, Streamlit, FAISS and RAG"
)
