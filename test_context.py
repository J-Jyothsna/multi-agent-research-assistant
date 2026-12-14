from context_builder import build_context


def test_context_respects_character_budget():
    metadata = {"source": "routing.pdf", "page": 1}
    results = [
        {"chunk_id": "routing", "text": "Routing rules determine eligibility.", "metadata": metadata},
        {"chunk_id": "oversized", "text": "x" * 2000, "metadata": metadata},
    ]

    context = build_context(results, max_chars=2000)
    assert context == "[Source 1] routing.pdf (page 1)\n> Routing rules determine eligibility."
    assert len(context) <= 2000
