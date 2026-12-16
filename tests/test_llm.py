from src.generation.llm import LLMGenerator


def test_llm():

    llm = LLMGenerator()

    prompt = """
    Answer this question in one sentence:
    What is artificial intelligence?
    """

    answer = llm.generate(prompt)

    print("LLM TEST SUCCESSFUL")
    print("AI Answer:", answer)


if __name__ == "__main__":
    test_llm()