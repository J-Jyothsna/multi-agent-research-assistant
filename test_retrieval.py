from threading import Barrier
from unittest.mock import Mock, patch

import pytest

from retrieval import hybrid_search, reranked_search


def test_searches_overlap_and_fuse_in_original_order_before_reranking():
    rendezvous = Barrier(2, timeout=5)
    semantic_chunk = {"chunk_id": "semantic", "text": "Semantic evidence", "metadata": {}}
    keyword_chunk = {"chunk_id": "keyword", "text": "Keyword evidence", "metadata": {}}

    def search(chunk):
        rendezvous.wait()
        return [chunk]

    reranker = Mock()
    reranker.predict.return_value = [0.25, 0.75]
    with (
        patch("retrieval.semantic_search", side_effect=lambda *a, **kw: search(semantic_chunk)) as semantic,
        patch("retrieval.keyword_search", side_effect=lambda *a, **kw: search(keyword_chunk)) as keyword,
        patch("retrieval._reranker", return_value=reranker),
    ):
        results = reranked_search("evidence", top_k=2, candidate_k=4)

    semantic.assert_called_once_with("evidence", top_k=4)
    keyword.assert_called_once_with("evidence", top_k=4)
    reranker.predict.assert_called_once_with([
        ("evidence", "Semantic evidence"), ("evidence", "Keyword evidence"),
    ])
    assert results == [
        {**keyword_chunk, "semantic_rank": None, "keyword_rank": 1, "rrf_score": 1 / 61, "rerank_score": 0.75},
        {**semantic_chunk, "semantic_rank": 1, "keyword_rank": None, "rrf_score": 1 / 61, "rerank_score": 0.25},
    ]


@pytest.mark.parametrize("failing_search", ["semantic_search", "keyword_search"])
def test_retrieval_propagates_either_search_failure_without_fusing(failing_search):
    error = RuntimeError("mock retrieval failed")
    with (
        patch("retrieval.semantic_search", return_value=[]) as semantic,
        patch("retrieval.keyword_search", return_value=[]) as keyword,
        patch("retrieval.reciprocal_rank_fusion") as fuse,
        patch("retrieval.rerank") as rerank,
    ):
        searches = {"semantic_search": semantic, "keyword_search": keyword}
        searches[failing_search].side_effect = error
        with pytest.raises(RuntimeError) as raised:
            reranked_search("evidence")

    assert raised.value is error
    semantic.assert_called_once()
    keyword.assert_called_once()
    fuse.assert_not_called()
    rerank.assert_not_called()


def test_empty_hybrid_query_skips_both_searches():
    with (
        patch("retrieval.semantic_search") as semantic,
        patch("retrieval.keyword_search") as keyword,
    ):
        assert hybrid_search("  ") == []

    semantic.assert_not_called()
    keyword.assert_not_called()
