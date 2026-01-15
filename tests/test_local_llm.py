# tests/test_local_llm.py

import pytest
from retrieval_qa.reasoning.local_llm import LocalLLM, ModelNotAvailable


def test_local_llm_loads():
    """Ensure LocalLLM loads the local HF model successfully."""
    llm = LocalLLM()

    backend = llm.backend_name()
    print("\nBackend Loaded:", backend)

    assert backend == "local", "LocalLLM did NOT load a local model!"


def test_local_llm_basic_generation():
    """Verify that generation works and produces real text."""
    llm = LocalLLM()
    output = llm.generate("What is blockchain?")

    print("\nLLM Generation Output:", output)

    assert isinstance(output, dict)
    assert "text" in output
    assert len(output["text"].strip()) > 0, "Local LLM returned empty output!"
    assert output["meta"]["backend"] == "local"


def test_local_llm_token_counts():
    """Check token counting logic."""
    llm = LocalLLM()
    text = "Blockchain ensures secure data integrity."

    tokens = llm.generate(text)["tokens_out"]

    print("\nToken Count:", tokens)

    assert tokens > 0
    assert isinstance(tokens, int)


def test_local_llm_refinement():
    """Test refinement mode (generate_refine)."""
    llm = LocalLLM()

    previous = "Blockchain is a distributed ledger."
    refined = llm.generate_refine(
        prompt="Explain blockchain in 2 sentences.",
        previous_answer=previous,
        refine_instructions="Make the answer more technical."
    )

    print("\nRefinement Output:", refined)

    assert isinstance(refined, dict)
    assert len(refined["text"].strip()) > 0


def test_local_llm_streaming():
    """Test streaming generator (yield full output once)."""
    llm = LocalLLM()

    stream = llm.stream_generate("Explain zero-knowledge proofs.")
    chunks = list(stream)

    print("\nStreaming Output:", chunks)

    assert len(chunks) > 0
    assert isinstance(chunks[0], str)
    assert len(chunks[0].strip()) > 0


def test_local_llm_no_fallbacks(monkeypatch):
    """Ensure HF Hub and OpenAI fallback do NOT trigger."""

    # disable HF Hub + OpenAI even if present
    monkeypatch.setenv("HF_HUB_TOKEN", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")

    llm = LocalLLM()

    backend = llm.backend_name()
    print("\nFallback Check Backend:", backend)

    assert backend == "local", "Fallback (HF/OpenAI) was incorrectly used!"
