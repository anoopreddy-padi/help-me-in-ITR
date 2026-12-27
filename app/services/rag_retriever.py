from dataclasses import dataclass
import hashlib
import logging
from pathlib import Path
import re
from typing import Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

from app.config import Settings
from app.schemas.itr_schemas import CitationChunk

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 384
RRF_K = 60

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
    "in", "for", "on", "with", "at", "by", "from", "as", "or", "and", "who",
    "what", "which", "when", "where", "how", "should", "can", "do", "does",
    "i", "my", "me", "take", "use", "file", "about", "tell", "difference",
    "differences", "between", "vs", "versus", "compare", "comparison", "explain",
    "please", "mean", "meaning",
}

TAX_CODE_PATTERN = re.compile(
    r"^(?:itr-[1-7]|115bac|87a|111a|112a|80c|80d|80ccd|44ad|44ada|44ae|hra|fa)$"
)


def _tokenize(text: str) -> List[str]:
    """Tokenize text while normalizing hyphenated/spaced/joined tax codes (e.g. ITR-2 <-> itr 2 <-> itr2)."""
    lowered = text.lower()
    # Normalize joined, spaced, or hyphenated forms like "ITR1", "itr 2", "itr-4" -> "itr-1 itr1"
    normalized = re.sub(r"\bitr[\s-]*([1-7])\b", r"itr-\1 itr\1", lowered)
    raw_tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", normalized)

    tokens: List[str] = []
    for tok in raw_tokens:
        if tok in STOP_WORDS:
            continue
        tokens.append(tok)
        if "-" in tok:
            parts = [p for p in tok.split("-") if p and p not in STOP_WORDS]
            tokens.extend(parts)
            joined = tok.replace("-", "")
            if joined != tok:
                tokens.append(joined)
    return tokens


def _hash_fallback_embedding(text: str, dim: int = EMBEDDING_DIM) -> List[float]:
    """Deterministic local 384-dim unit-norm fallback vector if fastembed model cannot download."""
    vec = [0.0] * dim
    tokens = _tokenize(text)
    if not tokens:
        return vec
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dim
        sign = 1.0 if (digest[2] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = sum(v * v for v in vec) ** 0.5
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


@dataclass
class IndexedChunk:
    point_id: int
    doc_id: str
    source_file: str
    section_title: str
    content: str


class HybridRAGRetriever:
    """Hybrid Retriever combining BM25Okapi sparse search + Qdrant dense search via RRF (k=60)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.chunks: List[IndexedChunk] = []
        self.bm25: Optional[BM25Okapi] = None
        self._embedder = None
        self._embedder_initialized = False

        if settings.qdrant_url == ":memory:":
            self.qdrant = QdrantClient(":memory:")
        else:
            self.qdrant = QdrantClient(url=settings.qdrant_url)

    def _get_embedder(self):
        """Lazily initialize FastEmbed (BAAI/bge-small-en-v1.5, 384-dim)."""
        if not self._embedder_initialized:
            self._embedder_initialized = True
            try:
                from fastembed import TextEmbedding

                self._embedder = TextEmbedding(model_name=self.settings.embedding_model)
                logger.info("Loaded FastEmbed model: %s", self.settings.embedding_model)
            except Exception as exc:
                logger.warning(
                    "FastEmbed model %s unavailable (%s); using deterministic hash embeddings.",
                    self.settings.embedding_model,
                    exc,
                )
                self._embedder = None
        return self._embedder

    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        embedder = self._get_embedder()
        if embedder is not None:
            return [vec.tolist() for vec in embedder.embed(texts)]
        return [_hash_fallback_embedding(t) for t in texts]

    @staticmethod
    def _split_markdown_sections(file_path: Path) -> List[IndexedChunk]:
        """Split a markdown rule file by H2 (##) sections into citable chunks, skipping empty H1 preambles."""
        raw = file_path.read_text(encoding="utf-8")
        sections = re.split(r"(?m)^##\s+", raw)
        chunks: List[IndexedChunk] = []
        stem = file_path.stem

        for idx, block in enumerate(sections):
            cleaned = block.strip()
            if not cleaned:
                continue
            lines = [ln for ln in cleaned.splitlines() if ln.strip()]
            # Skip H1-only file title preamble (idx == 0 with no body lines)
            if idx == 0 and len(lines) <= 1:
                continue
            section_title = lines[0].lstrip("#").strip()
            body = "\n".join(lines[1:]).strip()
            if not body:
                continue
            doc_id = f"{stem}#sec-{idx}"
            chunks.append(
                IndexedChunk(
                    point_id=0,
                    doc_id=doc_id,
                    source_file=file_path.name,
                    section_title=section_title,
                    content=body,
                )
            )
        return chunks

    def ingest_directory(self, kb_dir: str) -> int:
        """Index all markdown files in kb_dir into both BM25 and Qdrant."""
        base_path = Path(kb_dir)
        if not base_path.exists():
            logger.warning("Knowledge base directory not found: %s", kb_dir)
            return 0

        all_chunks: List[IndexedChunk] = []
        for md_file in sorted(base_path.glob("*.md")):
            all_chunks.extend(self._split_markdown_sections(md_file))

        for idx, chunk in enumerate(all_chunks, start=1):
            chunk.point_id = idx

        self.chunks = all_chunks
        if not self.chunks:
            self.bm25 = None
            return 0

        # 1. Build BM25 sparse index (repeat section_title twice to boost title relevance)
        tokenized_corpus = [
            _tokenize(f"{c.section_title} {c.section_title} {c.content}") for c in self.chunks
        ]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # 2. Build Qdrant dense index
        collection = self.settings.qdrant_collection
        if self.qdrant.collection_exists(collection):
            self.qdrant.delete_collection(collection)

        self.qdrant.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )

        embeddings = self._embed_texts([f"{c.section_title}\n{c.content}" for c in self.chunks])
        points = [
            PointStruct(
                id=chunk.point_id,
                vector=vec,
                payload={
                    "doc_id": chunk.doc_id,
                    "source_file": chunk.source_file,
                    "section_title": chunk.section_title,
                    "content": chunk.content,
                },
            )
            for chunk, vec in zip(self.chunks, embeddings)
        ]
        self.qdrant.upsert(collection_name=collection, points=points)
        return len(self.chunks)

    def retrieve(self, query: str, top_k: int = 4) -> List[CitationChunk]:
        """Execute Hybrid Search (BM25 + Qdrant Dense) and fuse rankings with RRF (k=60)."""
        if not self.chunks or self.bm25 is None:
            return []

        candidate_k = min(len(self.chunks), max(top_k * 2, 8))

        # 1. Sparse BM25 ranking
        query_tokens = _tokenize(query)
        bm25_scores = self.bm25.get_scores(query_tokens)
        bm25_ranked_indices = sorted(
            range(len(self.chunks)),
            key=lambda i: bm25_scores[i],
            reverse=True,
        )[:candidate_k]

        # 2. Dense Qdrant ranking
        query_vec = self._embed_texts([query])[0]
        dense_hits = self.qdrant.query_points(
            collection_name=self.settings.qdrant_collection,
            query=query_vec,
            limit=candidate_k,
        ).points

        chunk_by_doc_id: Dict[str, IndexedChunk] = {c.doc_id: c for c in self.chunks}
        rrf_scores: Dict[str, float] = {}

        for rank, idx in enumerate(bm25_ranked_indices, start=1):
            # Only reward BM25 matches that actually scored > 0
            if bm25_scores[idx] > 0:
                doc_id = self.chunks[idx].doc_id
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.5 / (RRF_K + rank)

        for rank, hit in enumerate(dense_hits, start=1):
            doc_id = str(hit.payload.get("doc_id", ""))
            if doc_id in chunk_by_doc_id:
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)

        # 3. Direct section-title boost so sections dedicated to a queried tax code
        # (e.g., "ITR-1 (Sahaj) Eligibility" and "ITR-2 Eligibility Triggers") outrank
        # short incidental mentions like "Filing Deadlines".
        query_token_set = set(query_tokens)
        query_tax_codes = {t for t in query_token_set if TAX_CODE_PATTERN.match(t)}
        if query_token_set:
            for chunk in self.chunks:
                title_tokens = set(_tokenize(chunk.section_title))
                if not title_tokens:
                    continue
                matched_tax_codes = query_tax_codes & title_tokens
                matched_general = query_token_set & title_tokens
                if matched_tax_codes:
                    rrf_scores[chunk.doc_id] = rrf_scores.get(chunk.doc_id, 0.0) + 0.025
                elif matched_general:
                    overlap = len(matched_general) / max(len(query_token_set), 1)
                    rrf_scores[chunk.doc_id] = rrf_scores.get(chunk.doc_id, 0.0) + 0.012 * overlap

        fused_doc_ids = sorted(
            rrf_scores.keys(),
            key=lambda d: rrf_scores[d],
            reverse=True,
        )[:top_k]

        return [
            CitationChunk(
                doc_id=chunk_by_doc_id[doc_id].doc_id,
                source_file=chunk_by_doc_id[doc_id].source_file,
                section_title=chunk_by_doc_id[doc_id].section_title,
                content=chunk_by_doc_id[doc_id].content,
                rrf_score=round(rrf_scores[doc_id], 6),
            )
            for doc_id in fused_doc_ids
        ]
