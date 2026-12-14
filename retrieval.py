import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import Lock
from typing import TypedDict

from ingestion import CHROMA_DIR, COLLECTION_NAME

_client_start_lock = Lock()


class ChunkResult(TypedDict):
    chunk_id: str
    text: str
    metadata: dict


class SearchResult(ChunkResult):
    source: str
    page: int
    chunk_index: int
    cosine_distance: float


class KeywordResult(ChunkResult):
    bm25_score: float


class HybridResult(ChunkResult):
    semantic_rank: int | None
    keyword_rank: int | None
    rrf_score: float


class RerankedResult(HybridResult):
    rerank_score: float


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


@lru_cache(maxsize=1)
def _embedding_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def _open_collection():
    if not CHROMA_DIR.is_dir():
        raise FileNotFoundError("Chroma index is missing. Run python ingestion.py first.")

    import chromadb

    # Chroma shares its client system by path during initialization.
    with _client_start_lock:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name=COLLECTION_NAME, embedding_function=None)
    configuration = getattr(collection, "configuration", None) or {}
    space = (configuration.get("hnsw") or {}).get("space")
    if space is None:
        space = (collection.metadata or {}).get("hnsw:space")
    if space != "cosine":
        raise ValueError(f"Expected cosine distance for {COLLECTION_NAME}, found {space!r}.")
    return collection


def semantic_search(query: str, top_k: int = 5) -> list[SearchResult]:
    query = query.strip()
    if not query:
        return []
    if top_k < 1:
        raise ValueError("top_k must be positive.")

    collection = _open_collection()
    count = collection.count()
    if count == 0:
        return []

    embedding = _embedding_model().encode(query, normalize_embeddings=True)
    matches = collection.query(
        query_embeddings=[embedding.tolist()],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )
    return [
        SearchResult(
            chunk_id=chunk_id,
            text=text,
            metadata=metadata,
            source=metadata["source"],
            page=metadata["page"],
            chunk_index=metadata["chunk_index"],
            cosine_distance=distance,
        )
        for chunk_id, text, metadata, distance in zip(
            matches["ids"][0],
            matches["documents"][0],
            matches["metadatas"][0],
            matches["distances"][0],
        )
    ]


def keyword_search(query: str, top_k: int = 5) -> list[KeywordResult]:
    query_tokens = tokenize(query)
    if not query_tokens:
        return []
    if top_k < 1:
        raise ValueError("top_k must be positive.")

    chunks = _open_collection().get(include=["documents", "metadatas"])
    if not chunks["ids"]:
        return []

    documents = [tokenize(text) for text in chunks["documents"]]
    query_terms = set(query_tokens)
    matching_indices = [
        index for index, tokens in enumerate(documents)
        if query_terms.intersection(tokens)
    ]
    if not matching_indices:
        return []

    from rank_bm25 import BM25Okapi

    scores = BM25Okapi(documents).get_scores(query_tokens)
    ranked = sorted(matching_indices, key=lambda index: scores[index], reverse=True)
    return [
        KeywordResult(
            chunk_id=chunks["ids"][index],
            text=chunks["documents"][index],
            metadata=chunks["metadatas"][index],
            bm25_score=float(scores[index]),
        )
        for index in ranked[:top_k]
    ]


def reciprocal_rank_fusion(
    semantic_results: list[SearchResult], keyword_results: list[KeywordResult], k: int = 60
) -> list[HybridResult]:
    if k < 0:
        raise ValueError("k must be nonnegative.")

    fused: dict[str, HybridResult] = {}
    for ranked_results, rank_field in (
        (semantic_results, "semantic_rank"),
        (keyword_results, "keyword_rank"),
    ):
        seen = set()
        for rank, result in enumerate(ranked_results, start=1):
            chunk_id = result["chunk_id"]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            if chunk_id not in fused:
                fused[chunk_id] = HybridResult(
                    chunk_id=chunk_id,
                    text=result["text"],
                    metadata=result["metadata"],
                    semantic_rank=None,
                    keyword_rank=None,
                    rrf_score=0.0,
                )
            fused[chunk_id][rank_field] = rank
            fused[chunk_id]["rrf_score"] += 1 / (k + rank)

    return sorted(fused.values(), key=lambda result: result["rrf_score"], reverse=True)


def hybrid_search(query: str, top_k: int = 5, candidate_k: int = 20) -> list[HybridResult]:
    if not query.strip():
        return []
    if top_k < 1 or candidate_k < 1:
        raise ValueError("top_k and candidate_k must be positive.")

    with ThreadPoolExecutor(max_workers=2) as executor:
        semantic = executor.submit(semantic_search, query, top_k=candidate_k)
        keyword = executor.submit(keyword_search, query, top_k=candidate_k)
        semantic_results = semantic.result()
        keyword_results = keyword.result()
    return reciprocal_rank_fusion(semantic_results, keyword_results)[:top_k]


def rerank(query: str, results: list[HybridResult], top_k: int = 5) -> list[RerankedResult]:
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    query = query.strip()
    if not query or not results:
        return []

    pairs = [(query, result["text"]) for result in results]
    scores = _reranker().predict(pairs)
    scored = [
        RerankedResult(**result, rerank_score=float(score))
        for result, score in zip(results, scores, strict=True)
    ]
    return sorted(scored, key=lambda result: result["rerank_score"], reverse=True)[:top_k]


def reranked_search(query: str, top_k: int = 5, candidate_k: int = 20) -> list[RerankedResult]:
    if top_k < 1 or candidate_k < 1:
        raise ValueError("top_k and candidate_k must be positive.")
    if not query.strip():
        return []

    candidates = hybrid_search(query, top_k=candidate_k, candidate_k=candidate_k)
    return rerank(query, candidates, top_k=top_k)


def main():
    parser = argparse.ArgumentParser(description="Search the indexed PDF chunks.")
    parser.add_argument("query", help="Text to search for.")
    parser.add_argument("--top-k", type=int, default=5, help="Maximum number of results.")
    methods = {
        "semantic": semantic_search,
        "keyword": keyword_search,
        "hybrid": hybrid_search,
        "reranked": reranked_search,
    }
    parser.add_argument("--method", choices=methods, default="semantic")
    args = parser.parse_args()
    try:
        results = methods[args.method](args.query, args.top_k)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
