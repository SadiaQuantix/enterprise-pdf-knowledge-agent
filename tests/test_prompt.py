
import pytest

from src.generation.prompt import build_prompt


@pytest.fixture
def retrieved_chunks():
    return [
        {
            "score": 0.85,
            "metadata": {
                "source": "AI_Guide.pdf",
                "page_number": 2,
                "chunk_number": 1,
                "text": "Machine learning is a subset of artificial intelligence."
            }
        },
        {
            "score": 0.78,
            "metadata": {
                "source": "AI_Guide.pdf",
                "page_number": 3,
                "chunk_number": 1,
                "text": "Deep learning uses neural networks."
            }
        }
    ]


def test_prompt_generation(retrieved_chunks):

    prompt = build_prompt(
        "What is machine learning?",
        retrieved_chunks
    )

    assert isinstance(prompt, str)
    assert "What is machine learning?" in prompt
    assert "Machine learning is a subset of artificial intelligence." in prompt
    assert "Deep learning uses neural networks." in prompt
    assert "AI_Guide.pdf" in prompt
    assert "Page: 2" in prompt
    assert "Page: 3" in prompt


def test_prompt_rejects_empty_question(retrieved_chunks):

    with pytest.raises(ValueError):
        build_prompt("", retrieved_chunks)


def test_prompt_rejects_empty_chunks():

    with pytest.raises(ValueError):
        build_prompt(
            "What is machine learning?",
            []
        )


def test_prompt_rejects_empty_context():

    chunks = [
        {
            "score": 0.85,
            "metadata": {
                "source": "AI_Guide.pdf",
                "page_number": 2,
                "text": "   "
            }
        }
    ]

    with pytest.raises(ValueError):
        build_prompt(
            "What is machine learning?",
            chunks
        )
