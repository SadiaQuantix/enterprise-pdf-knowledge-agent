
import gc
import logging
import tempfile
from pathlib import Path

import pymupdf
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field

from src.generation.rag_pipeline import RAGPipeline


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_FILE_SIZE = 10 * 1024 * 1024
UPLOAD_CHUNK_SIZE = 1024 * 1024


app = FastAPI(
    title="Enterprise PDF Knowledge Agent",
    description="AI-powered PDF question answering using RAG.",
    version="1.0.0"
)

rag = RAGPipeline()


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=10, ge=1)
    source: str | None = None


@app.get("/")
def home():
    return {
        "message": "Enterprise PDF Knowledge Agent API",
        "status": "running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/ingest")
async def ingest_pdf(file: UploadFile = File(...)):

    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    filename = Path(
        file.filename.replace("\\", "/")
    ).name

    if not filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename."
        )

    try:
        # Ignore cleanup errors if Windows temporarily locks a failed PDF.
        with tempfile.TemporaryDirectory(
            ignore_cleanup_errors=True
        ) as temp_dir:

            temp_path = Path(temp_dir) / filename
            total_size = 0

            with open(temp_path, "wb") as temp_file:

                while True:
                    chunk = await file.read(UPLOAD_CHUNK_SIZE)

                    if not chunk:
                        break

                    total_size += len(chunk)

                    if total_size > MAX_FILE_SIZE:
                        raise HTTPException(
                            status_code=413,
                            detail="PDF file exceeds the 10 MB size limit."
                        )

                    temp_file.write(chunk)

            # Check PDF signature before opening with PyMuPDF.
            with open(temp_path, "rb") as check_file:
                header = check_file.read(1024)

            if b"%PDF-" not in header:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded file is not a valid PDF."
                )

            # Validate PDF structure.
            try:
                with pymupdf.open(temp_path) as document:

                    if not document.is_pdf:
                        raise HTTPException(
                            status_code=400,
                            detail="Uploaded file is not a valid PDF."
                        )

                    if document.needs_pass:
                        raise HTTPException(
                            status_code=400,
                            detail="Password-protected PDFs are not supported."
                        )

            except HTTPException:
                raise

            except Exception as error:
                gc.collect()

                raise HTTPException(
                    status_code=400,
                    detail="Uploaded file is not a valid or readable PDF."
                ) from error

            chunks_count = rag.ingest_pdf(str(temp_path))

        return {
            "message": "PDF ingested successfully.",
            "filename": filename,
            "chunks_created": chunks_count
        }

    except HTTPException:
        raise

    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        logger.exception("Unexpected PDF ingestion error")

        raise HTTPException(
            status_code=500,
            detail="PDF ingestion failed."
        ) from error

    finally:
        await file.close()


@app.post("/ask")
def ask_question(request: QuestionRequest):

    try:
        return rag.ask(
            question=request.question,
            top_k=request.top_k,
            source=request.source
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        logger.exception("Question answering failed")

        raise HTTPException(
            status_code=500,
            detail="Question answering failed."
        ) from error
