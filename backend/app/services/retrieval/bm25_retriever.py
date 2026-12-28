"""
BM25 sparse retrieval service.

Uses rank-bm25 (BM25Okapi) for keyword-based retrieval. The index is
persisted to disk alongside chunk metadata so it survives restarts.
"""

import json
import logging
import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.core.interfaces import Chunk, ScoredChunk

logger = logging.getLogger(__name__)


# Words that shape a question but say nothing about its subject. They are rare in a regulation,
# so without this list BM25 would treat them as the most important words of the question.
STOP_WORDS = frozenset(
    "ما هو هي هل من في على الى عن ان او ام مع بعد قبل كل كم كيف متى اين لماذا ماذا التي الذي الذين ذلك هذا هذه "
    "تلك هناك لا لم لن قد ثم اذا لو حتى به بها له لها فيه فيها عليه عليها منه منها وهو وهي كان يكون تكون "
    "ايه ازاي امتى فين ليه مين كام ده دي دول اللي عايز عاوز محتاج محتاجين ينفع ممكن يجوز لازم انا احنا مش بس كده "
    "طب عشان علشان بتاع بتقول هات اشرح نص المقصود".split()
)

_PREFIXES = ("وال", "بال", "كال", "فال", "ال", "لل")
_SUFFIXES = ("ها", "ات", "ون", "ين", "ان", "يه", "ه", "ي")


def light_stem(word: str) -> str:
    """Strip the article, a joined "and", and common endings, always leaving three letters.

    Follows the light10 idea: it is not a root finder, it only makes المورد, الموردين and وموردون meet.
    """
    if not ("\u0621" <= word[0] <= "\u064a"):
        return word
    if word.startswith("و") and len(word) > 4 and not word.startswith("وال"):
        word = word[1:]
    for prefix in _PREFIXES:
        if word.startswith(prefix) and len(word) - len(prefix) >= 3:
            word = word[len(prefix):]
            break
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    return word


class BM25Retriever:
    """BM25 sparse keyword retrieval with persistence."""

    RELATED_WEIGHT = 0.3  # added synonyms help, but never outweigh the words the person typed
    INDEX_FILE = "bm25_index.pkl"
    CHUNKS_FILE = "bm25_chunks.json"

    def __init__(self, persist_directory: str):
        self.persist_directory = Path(persist_directory).resolve()
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self._index: BM25Okapi | None = None
        self._chunks: list[Chunk] = []
        self._tokenized_corpus: list[list[str]] = []
        self._load_from_disk()

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Add chunks to the BM25 index and persist."""
        if not chunks:
            return

        self._chunks.extend(chunks)
        self._rebuild_index()
        self._save_to_disk()
        logger.info(f"BM25 index updated: {len(self._chunks)} total chunks")

    def remove_document(self, document_id: str) -> int:
        """Remove all chunks for a document and rebuild the index."""
        original_count = len(self._chunks)
        self._chunks = [c for c in self._chunks if c.document_id != document_id]
        removed = original_count - len(self._chunks)

        if removed > 0:
            self._rebuild_index()
            self._save_to_disk()
            logger.info(f"Removed {removed} chunks for document {document_id} from BM25 index")

        return removed

    def retrieve(
        self, query: str, top_k: int = 30, filter_dict: dict | None = None, related: str = ""
    ) -> list[ScoredChunk]:
        """Retrieve top-k chunks by BM25 score, with optional exact metadata filtering."""
        if not self._index or not self._chunks:
            return []

        tokenized_query = self._tokenize(query)
        scores = self._index.get_scores(tokenized_query)
        extra = [t for t in dict.fromkeys(self._tokenize(related)) if t not in tokenized_query]
        if extra:
            scores = scores + self.RELATED_WEIGHT * self._index.get_scores(extra)

        # Get top-k indices sorted by score descending
        scored_indices = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )[:top_k]

        # Apply filter_dict if provided
        req_article = filter_dict.get("article_number") if filter_dict else None

        results: list[ScoredChunk] = []
        for idx, score in scored_indices:
            if score > 0:
                chunk = self._chunks[idx]
                if req_article and chunk.article_number != req_article:
                    continue

                results.append(ScoredChunk(
                    chunk=chunk,
                    score=float(score),
                    source="sparse",
                ))

        return results[:top_k] if filter_dict else results

    def retrieve_all_for_article(self, article_number: str) -> list[ScoredChunk]:
        """Fetch ALL chunks whose article_number matches exactly.

        Unlike `retrieve()`, this does NOT use BM25 scoring — it does a
        direct metadata scan. Used for exact article lookup so no subclause
        is silently dropped due to a zero BM25 score.

        Returns chunks ordered by chunk_index_within_article.
        """
        if not self._chunks:
            return []

        matched = [
            c for c in self._chunks
            if c.article_number == article_number
        ]

        if not matched:
            return []

        # Sort by structural position
        matched.sort(key=lambda c: (c.chunk_index_within_article, c.chunk_index))

        return [
            ScoredChunk(chunk=c, score=1.0, source="exact_article_bm25")
            for c in matched
        ]

    def get_article_chunk_count(self, article_number: str) -> int:
        """Return how many chunks exist for a given article number."""
        return sum(1 for c in self._chunks if c.article_number == article_number)

    def get_stats(self) -> dict:
        """Return index statistics."""
        return {
            "total_chunks": len(self._chunks),
            "index_loaded": self._index is not None,
            "persist_directory": str(self.persist_directory),
        }

    def _rebuild_index(self) -> None:
        """Rebuild the BM25 index from the current chunk list."""
        if not self._chunks:
            self._index = None
            self._tokenized_corpus = []
            return

        self._tokenized_corpus = [self._tokenize(c.text) for c in self._chunks]
        self._index = BM25Okapi(self._tokenized_corpus)

    def _tokenize(self, text: str) -> list[str]:
        """Arabic-aware tokenizer: one spelling per letter, no question words, light stems."""
        text = text.lower()
        # Remove diacritics (tashkeel) first, so they never hide the end of a word
        text = re.sub(r"[\u064B-\u0652]", "", text)
        # Remove tatweel (kashida)
        text = re.sub(r"\u0640+", "", text)
        # Normalize Alef variants (أ/إ/آ → ا) for matching
        text = re.sub(r"[أإآ]", "ا", text)
        # Normalize Teh Marbuta (ة → ه) for matching
        text = re.sub(r"ة\b", "ه", text)
        # Strip punctuation but keep Arabic/Latin characters
        text = re.sub(r"[^\w\s]", " ", text)
        tokens = text.split()
        return [light_stem(t) for t in tokens if len(t) > 1 and t not in STOP_WORDS]

    def _save_to_disk(self) -> None:
        """Persist the BM25 index and chunk metadata to disk."""
        try:
            self.persist_directory.mkdir(parents=True, exist_ok=True)
            # Save BM25 index
            index_path = self.persist_directory / self.INDEX_FILE
            with open(index_path, "wb") as f:
                pickle.dump({
                    "index": self._index,
                    "tokenized_corpus": self._tokenized_corpus,
                }, f)

            # Save chunk metadata as JSON
            chunks_path = self.persist_directory / self.CHUNKS_FILE
            chunks_data = []
            for c in self._chunks:
                chunks_data.append({
                    "chunk_id": c.chunk_id,
                    "text": c.text,
                    "document_id": c.document_id,
                    "document_name": c.document_name,
                    "page_number": c.page_number,
                    "page_range": c.page_range,
                    "section_heading": c.section_heading,
                    "parent_chunk_id": c.parent_chunk_id,
                    "chunk_index": c.chunk_index,
                    "source_type": c.source_type,
                    "article_number": c.article_number,
                    "article_number_raw": c.article_number_raw,
                    "article_title": c.article_title,
                    "subclause_label": c.subclause_label,
                    "page_start": c.page_start,
                    "page_end": c.page_end,
                    "parent_article_id": c.parent_article_id,
                    "chunk_index_within_article": c.chunk_index_within_article,
                    "legal_scope": c.legal_scope,
                    "chapter_heading": c.chapter_heading,
                    "chunk_level": c.chunk_level,
                    "parent_id": c.parent_id,
                    "is_definition": c.is_definition,
                    "is_toc": c.is_toc,
                    "external_references": c.external_references,
                    "has_financial_limits": c.has_financial_limits,
                    "ocr_confidence": c.ocr_confidence,
                    "extraction_method": c.extraction_method,
                })
            with open(chunks_path, "w", encoding="utf-8") as f:
                json.dump(chunks_data, f, ensure_ascii=False, indent=2)

        except Exception as e:
            logger.error(f"Failed to save BM25 index: {e}")

    def _load_from_disk(self) -> None:
        """Load BM25 index and chunk metadata from disk if available."""
        try:
            chunks_path = self.persist_directory / self.CHUNKS_FILE
            index_path = self.persist_directory / self.INDEX_FILE

            if not chunks_path.exists() or not index_path.exists():
                return

            # Load chunks
            with open(chunks_path, "r", encoding="utf-8") as f:
                chunks_data = json.load(f)
            self._chunks = [
                Chunk(
                    chunk_id=d["chunk_id"],
                    text=d["text"],
                    document_id=d["document_id"],
                    document_name=d["document_name"],
                    page_number=d["page_number"],
                    page_range=d.get("page_range", ""),
                    section_heading=d.get("section_heading", ""),
                    parent_chunk_id=d.get("parent_chunk_id", ""),
                    chunk_index=d.get("chunk_index", 0),
                    source_type=d.get("source_type", "pdf"),
                    article_number=d.get("article_number", ""),
                    article_number_raw=d.get("article_number_raw", ""),
                    article_title=d.get("article_title", ""),
                    subclause_label=d.get("subclause_label", ""),
                    page_start=d.get("page_start", 0),
                    page_end=d.get("page_end", 0),
                    parent_article_id=d.get("parent_article_id", ""),
                    chunk_index_within_article=d.get("chunk_index_within_article", 0),
                    legal_scope=d.get("legal_scope", "general"),
                    chapter_heading=d.get("chapter_heading", ""),
                    chunk_level=d.get("chunk_level", "child_clause"),
                    parent_id=d.get("parent_id", ""),
                    is_definition=d.get("is_definition", False),
                    is_toc=d.get("is_toc", False),
                    external_references=d.get("external_references", []),
                    has_financial_limits=d.get("has_financial_limits", False),
                    ocr_confidence=d.get("ocr_confidence", 0.0),
                    extraction_method=d.get("extraction_method", "unknown"),
                )
                for d in chunks_data
            ]

            # Load BM25 index
            with open(index_path, "rb") as f:
                data = pickle.load(f)
                self._index = data["index"]
                self._tokenized_corpus = data["tokenized_corpus"]

            logger.info(f"Loaded BM25 index with {len(self._chunks)} chunks from disk")

        except Exception as e:
            logger.warning(f"Could not load BM25 index from disk: {e}")
            self._chunks = []
            self._index = None
