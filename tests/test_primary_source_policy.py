from app.core.interfaces import Chunk, ScoredChunk
from app.services.query_engine import QueryEngine


def _engine(*, primary_source_only: bool) -> QueryEngine:
    return QueryEngine(
        dense_retriever=object(),
        bm25_retriever=object(),
        hybrid_fusion=object(),
        reranker=None,
        context_builder=object(),
        llm_provider=object(),
        response_validator=object(),
        enable_reranker=False,
        primary_source_only=primary_source_only,
        primary_source_filename="لائحة تجريبية.docx",
    )


def _scored(name: str) -> ScoredChunk:
    return ScoredChunk(
        chunk=Chunk(chunk_id=name, text="text", document_name=name),
        score=1.0,
        source="test",
    )


def test_primary_source_only_filters_non_primary_chunks() -> None:
    engine = _engine(primary_source_only=True)
    results = engine._filter_primary_source(
        [
            _scored("لائحة تجريبية.docx"),
            _scored("other-knowledge.docx"),
            _scored("/tmp/لائحة تجريبية.docx"),
        ]
    )

    assert [result.chunk.document_name for result in results] == [
        "لائحة تجريبية.docx",
        "/tmp/لائحة تجريبية.docx",
    ]


def test_primary_source_filter_is_disabled_when_configured_off() -> None:
    engine = _engine(primary_source_only=False)
    results = [_scored("first.docx"), _scored("other.pdf")]

    assert engine._filter_primary_source(results) == results
