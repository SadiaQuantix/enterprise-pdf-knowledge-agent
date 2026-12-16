
import pytest
from unittest.mock import MagicMock

from src.generation.rag_pipeline import RAGPipeline


@pytest.fixture
def pipeline():

    rag = RAGPipeline.__new__(RAGPipeline)

    rag.retriever = MagicMock()
    rag.llm = MagicMock()

    return rag


def test_rag_answer_generation(pipeline):

    pipeline.retriever.retrieve.return_value = [
        {
            "score": 0.85,
            "metadata": {
                "source": "AI.pdf",
                "page_number": 2,
                "text": "Machine learning is a subset of AI."
            }
        }
    ]

    pipeline.llm.generate.return_value = (
        "Machine learning is a subset of AI. "
        "(Source: AI.pdf, Page: 2)"
    )

    result = pipeline.ask("What is machine learning?")

    assert "Machine learning" in result["answer"]
    assert result["sources"][0]["source"] == "AI.pdf"
    assert result["sources"][0]["page"] == 2
    assert result["sources"][0]["score"] == 0.85

    pipeline.retriever.retrieve.assert_called_once_with(
        "What is machine learning?",
        top_k=10,
        source=None
    )


def test_no_relevant_information(pipeline):

    pipeline.retriever.retrieve.return_value = []

    result = pipeline.ask("What is the capital of Japan?")

    assert result["answer"] == (
        "The provided documents do not contain this information."
    )
    assert result["sources"] == []

    pipeline.llm.generate.assert_not_called()


def test_source_specific_fallback(pipeline):

    pipeline.retriever.retrieve.return_value = []

    result = pipeline.ask(
        "What is machine learning?",
        source="AI.pdf"
    )

    assert result["answer"] == (
        "No relevant information found in AI.pdf."
    )
    assert result["sources"] == []

    pipeline.retriever.retrieve.assert_called_once_with(
        "What is machine learning?",
        top_k=10,
        source="AI.pdf"
    )

    pipeline.llm.generate.assert_not_called()


def test_empty_question_rejected(pipeline):

    with pytest.raises(ValueError, match="Question"):
        pipeline.ask("")


def test_whitespace_question_rejected(pipeline):

    with pytest.raises(ValueError, match="Question"):
        pipeline.ask("   ")


def test_non_string_question_rejected(pipeline):

    with pytest.raises(ValueError, match="Question"):
        pipeline.ask(None)


def test_invalid_top_k_rejected(pipeline):

    with pytest.raises(ValueError, match="top_k"):
        pipeline.ask("What is AI?", top_k=0)


def test_negative_top_k_rejected(pipeline):

    with pytest.raises(ValueError, match="top_k"):
        pipeline.ask("What is AI?", top_k=-1)


def test_custom_top_k_forwarded(pipeline):

    pipeline.retriever.retrieve.return_value = []

    pipeline.ask("What is AI?", top_k=5)

    pipeline.retriever.retrieve.assert_called_once_with(
        "What is AI?",
        top_k=5,
        source=None
    )


def test_llm_called_with_generated_prompt(pipeline):

    pipeline.retriever.retrieve.return_value = [
        {
            "score": 0.9,
            "metadata": {
                "source": "AI.pdf",
                "page_number": 1,
                "text": "Artificial intelligence."
            }
        }
    ]

    pipeline.llm.generate.return_value = "AI answer."

    result = pipeline.ask("What is AI?")

    pipeline.llm.generate.assert_called_once()

    prompt = pipeline.llm.generate.call_args[0][0]

    assert "What is AI?" in prompt
    assert "Artificial intelligence." in prompt
    assert result["answer"] == "AI answer."


def test_multiple_sources_preserved(pipeline):

    pipeline.retriever.retrieve.return_value = [
        {
            "score": 0.95,
            "metadata": {
                "source": "AI.pdf",
                "page_number": 2,
                "text": "AI information."
            }
        },
        {
            "score": 0.82,
            "metadata": {
                "source": "ML.pdf",
                "page_number": 4,
                "text": "ML information."
            }
        }
    ]

    pipeline.llm.generate.return_value = "Combined answer."

    result = pipeline.ask("Explain AI and ML.")

    assert len(result["sources"]) == 2
    assert result["sources"][0]["source"] == "AI.pdf"
    assert result["sources"][1]["source"] == "ML.pdf"
    assert result["sources"][0]["page"] == 2
    assert result["sources"][1]["page"] == 4


def test_source_scores_preserved(pipeline):

    pipeline.retriever.retrieve.return_value = [
        {
            "score": 0.91,
            "metadata": {
                "source": "AI.pdf",
                "page_number": 3,
                "text": "AI content."
            }
        },
        {
            "score": 0.76,
            "metadata": {
                "source": "ML.pdf",
                "page_number": 5,
                "text": "ML content."
            }
        }
    ]

    pipeline.llm.generate.return_value = "Answer."

    result = pipeline.ask("Explain both documents.")

    scores = [
        item["score"]
        for item in result["sources"]
    ]

    assert scores == [0.91, 0.76]
