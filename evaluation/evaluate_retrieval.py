"""Measures how often the right article is found, before any language model is involved.

Every question goes through the same path the app uses (QueryEngine.prepare_for_streaming), once
per search setup. The "tuning" questions were used while improving the search; the "final" ones were
written before the keyword search was changed and only measured. No API key is needed. Run from the project root:

    python evaluation/evaluate_retrieval.py
"""

import asyncio
import json
import logging
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.schemas.query import QueryRequest  # noqa: E402
from app.services.chunking.structure_aware_chunker import StructureAwareChunker  # noqa: E402
from app.services.embeddings.sentence_transformer_embedder import SentenceTransformerEmbedder  # noqa: E402
from app.services.generation.context_builder import ContextBuilder  # noqa: E402
from app.services.generation.response_validator import ResponseValidator  # noqa: E402
from app.services.parsing.multi_parser import MultiFormatParser  # noqa: E402
from app.services.query_engine import QueryEngine  # noqa: E402
from app.services.retrieval.bm25_retriever import BM25Retriever  # noqa: E402
from app.services.retrieval.chroma_store import ChromaVectorStore  # noqa: E402
from app.services.retrieval.dense_retriever import DenseRetriever  # noqa: E402
from app.services.retrieval.hybrid_fusion import HybridFusion  # noqa: E402

DOCUMENT = ROOT / "samples" / "sample_regulation.docx"
QUESTIONS = ROOT / "evaluation" / "questions.json"
REPORT = ROOT / "evaluation" / "results.json"
TOP = 6


class Off:
    """Stands in for the half of the search that a setup leaves out."""

    async def retrieve(self, *args, **kwargs):
        return []


class KeywordsOff(BM25Retriever):
    """Still finds an article asked for by number, but adds nothing to the search."""

    def retrieve(self, *args, **kwargs):
        return []


async def index(folder: Path, embedder):
    parsed = MultiFormatParser().parse(str(DOCUMENT))
    chunks = StructureAwareChunker().chunk(parsed, "sample")
    vectors = ChromaVectorStore(persist_directory=str(folder / "vectors"))
    vectors.add_chunks(
        [c.chunk_id for c in chunks],
        await embedder.embed_batch([c.text for c in chunks]),
        [c.text for c in chunks],
        [{"article_number": c.article_number, "legal_scope": c.legal_scope, "document_id": "sample",
          "document_name": DOCUMENT.name, "page_number": c.page_number} for c in chunks],
    )
    keywords, keywords_off = BM25Retriever(str(folder / "words")), KeywordsOff(str(folder / "none"))
    keywords.add_chunks(chunks)
    keywords_off.add_chunks(chunks)
    return DenseRetriever(embedder, vectors), keywords, keywords_off


async def articles_found(engine: QueryEngine, question: str) -> list[str]:
    context, _ = await engine.prepare_for_streaming(QueryRequest(question=question))
    found = [c.chunk.article_number for c in context.final_chunks] if context else []
    return list(dict.fromkeys(found))[:TOP]


def score(ranks: list[int | None]) -> dict:
    total = len(ranks)
    return {
        "questions": total,
        "first": round(sum(r == 1 for r in ranks) / total, 3),
        "in_top_3": round(sum(r is not None and r <= 3 for r in ranks) / total, 3),
        "mrr": round(sum(1 / r for r in ranks if r) / total, 3),
    }


async def main() -> dict:
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    embedder = SentenceTransformerEmbedder()
    kind = embedder.model_name if embedder.is_semantic else "word hashing (no embedding model)"
    report = {"vectors": kind, "setups": {}}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        vectors, keywords, keywords_off = await index(Path(folder), embedder)
        setups = {"keywords only": (Off(), keywords)}
        if embedder.is_semantic:
            setups |= {"vectors only": (vectors, keywords_off), "both": (vectors, keywords)}
        for name, (dense, sparse) in setups.items():
            engine = QueryEngine(dense, sparse, HybridFusion(), None, ContextBuilder(), None, ResponseValidator(), enable_reranker=False)
            ranks, missed = {}, []
            for item in questions:
                found = await articles_found(engine, item["q"])
                rank = found.index(item["article"]) + 1 if item["article"] in found else None
                ranks.setdefault(item["set"], []).append(rank)
                ranks.setdefault(f"{item['set']}, {item['kind']}", []).append(rank)
                if rank != 1:
                    missed.append({"set": item["set"], "q": item["q"], "expected": item["article"], "found": found})
            report["setups"][name] = {
                **{group: score(values) for group, values in ranks.items()},
                "not_first": missed,
            }
    return report


if __name__ == "__main__":
    logging.disable(logging.WARNING)
    result = asyncio.run(main())
    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("vectors:", result["vectors"])
    for setup, groups in result["setups"].items():
        for group, values in groups.items():
            if group != "not_first":
                print(f"{setup:14} {group:20} n={values['questions']:<3} first={values['first']:.1%} top3={values['in_top_3']:.1%} mrr={values['mrr']}")
