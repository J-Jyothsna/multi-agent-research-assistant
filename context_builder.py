import json
import re
from collections.abc import Iterable

from retrieval import RerankedResult


class EvidenceContext:
    """Append whole evidence chunks while preserving previously assigned labels."""

    def __init__(
        self, max_chars: int = 4000, *, text: str = "", sources: dict[str, int] | None = None
    ):
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
            raise ValueError("max_chars must be a positive integer.")
        self.max_chars = max_chars
        self.text = text
        self.sources = dict(sources or {})
        self._source_count = max(self.sources.values(), default=0)
        if text and not self.sources:
            # Older workflow states retained only the rendered context.
            labels = re.findall(r"^\[Source ([0-9]{1,6})\] ", text, re.MULTILINE)
            self._source_count = max(map(int, labels), default=0)

    def add(self, results: Iterable[RerankedResult]) -> str:
        """Append results that fit and return the newly admitted evidence."""
        chunks = []
        sources = {}
        seen = set(self.sources)
        remaining = self.max_chars - len(self.text)
        for result in results:
            chunk_id = result["chunk_id"]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            if not result["text"].strip():
                continue

            metadata = result["metadata"]
            number = self._source_count + len(chunks) + 1
            source = json.dumps(str(metadata["source"]), ensure_ascii=False)[1:-1]
            page = json.dumps(str(metadata["page"]), ensure_ascii=False)[1:-1]
            header = f"[Source {number}] {source} (page {page})"
            quoted_text = "\n".join(f"> {line}" for line in result["text"].splitlines())
            chunk = f"{header}\n{quoted_text}"
            cost = len(chunk) + (2 if self.text or chunks else 0)
            if cost > remaining:
                continue

            chunks.append(chunk)
            sources[chunk_id] = number
            remaining -= cost

        added = "\n\n".join(chunks)
        if added:
            self.text = "\n\n".join(filter(None, (self.text, added)))
            self.sources.update(sources)
            self._source_count += len(chunks)
        return added


def build_context(results: Iterable[RerankedResult], max_chars: int = 4000) -> str:
    """Assemble whole chunks in reranked order within a positive character budget."""
    return EvidenceContext(max_chars).add(results)
