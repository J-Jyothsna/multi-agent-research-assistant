import hashlib
import json
import logging
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = PROJECT_DIR / "documents"
CHROMA_DIR = PROJECT_DIR / "chroma_db"
COLLECTION_NAME = "research_documents"
BATCH_SIZE = 64
logger = logging.getLogger(__name__)


def extract_chunks(pdf_path, splitter):
    import pymupdf

    chunks = []
    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text().strip()
            if not text:
                continue
            for chunk_index, chunk in enumerate(splitter.split_text(text)):
                metadata = {
                    "source": pdf_path.name,
                    "page": page_number,
                    "chunk_index": chunk_index,
                }
                identity = json.dumps([pdf_path.name, page_number, chunk_index, chunk])
                chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
                chunks.append((chunk_id, chunk, metadata))
    return chunks


def index_document(collection, model, source, chunks):
    existing_ids = set(collection.get(where={"source": source}, include=[])["ids"])
    current_ids = {chunk_id for chunk_id, _, _ in chunks}
    new_chunks = [chunk for chunk in chunks if chunk[0] not in existing_ids]
    if new_chunks and model is None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2")

    for offset in range(0, len(new_chunks), BATCH_SIZE):
        ids, texts, metadata = zip(*new_chunks[offset : offset + BATCH_SIZE])
        embeddings = model.encode(
            list(texts), batch_size=BATCH_SIZE, normalize_embeddings=True
        )
        collection.upsert(
            ids=list(ids),
            documents=list(texts),
            embeddings=embeddings.tolist(),
            metadatas=list(metadata),
        )

    # Keep the previous index intact until extraction and upserts have succeeded.
    stale_ids = sorted(existing_ids - current_ids)
    for offset in range(0, len(stale_ids), BATCH_SIZE):
        collection.delete(ids=stale_ids[offset : offset + BATCH_SIZE])

    logger.info(
        "%s: %d total chunks, %d reused, %d newly indexed, %d deleted",
        source,
        len(chunks),
        len(chunks) - len(new_chunks),
        len(new_chunks),
        len(stale_ids),
    )
    return model


def main():
    if DOCUMENTS_DIR.resolve() != DOCUMENTS_DIR:
        logger.error("The documents directory must be located inside the project.")
        return 1
    if not DOCUMENTS_DIR.is_dir():
        logger.warning("Input directory is missing: %s", DOCUMENTS_DIR)
        return 0

    pdf_paths = []
    for path in sorted(DOCUMENTS_DIR.iterdir()):
        if path.suffix.lower() != ".pdf":
            continue
        if path.resolve().parent != DOCUMENTS_DIR:
            logger.warning("Skipping PDF that points outside documents: %s", path.name)
        elif path.is_file():
            pdf_paths.append(path)
    if not pdf_paths:
        logger.warning("No PDFs found in %s", DOCUMENTS_DIR)
        return 0

    import chromadb
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )
    model = None
    failed = False
    for pdf_path in pdf_paths:
        try:
            chunks = extract_chunks(pdf_path, splitter)
        except Exception as error:
            logger.error("Could not extract %s: %s", pdf_path.name, error)
            failed = True
            continue
        model = index_document(collection, model, pdf_path.name, chunks)
        if not chunks:
            logger.warning("No extractable text in %s", pdf_path.name)
    return int(failed)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
