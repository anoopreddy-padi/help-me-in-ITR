"""CLI script to ingest markdown tax rules into Qdrant + BM25 index."""

import logging

from app.config import get_settings
from app.services.rag_retriever import HybridRAGRetriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    settings = get_settings()
    retriever = HybridRAGRetriever(settings)
    count = retriever.ingest_directory(settings.kb_data_dir)
    logger.info(
        "Successfully indexed %d chunks from '%s' into collection '%s' (%s).",
        count,
        settings.kb_data_dir,
        settings.qdrant_collection,
        settings.qdrant_url,
    )


if __name__ == "__main__":
    main()
