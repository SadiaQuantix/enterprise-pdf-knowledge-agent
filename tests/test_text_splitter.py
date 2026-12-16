
from src.ingestion.text_splitter import split_text


def test_text_splitting():
    text = (
        "Artificial intelligence is transforming industries. "
        "Machine learning enables systems to learn from data. "
        "Deep learning uses neural networks. "
    ) * 30

    chunks = split_text(
        text,
        chunk_size=200,
        chunk_overlap=40
    )

    assert len(chunks) > 1
    assert all(len(chunk) > 0 for chunk in chunks)

    print("TEXT SPLITTER TEST SUCCESSFUL")
    print("Total chunks:", len(chunks))
    print("First chunk:", chunks[0])
    print("First chunk length:", len(chunks[0]))


if __name__ == "__main__":
    test_text_splitting()
