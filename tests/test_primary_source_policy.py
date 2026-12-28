import asyncio
from types import SimpleNamespace

from app.core.interfaces import Chunk, ScoredChunk
from app.services.primary_source import ensure_primary_source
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


def test_app_still_starts_when_the_first_document_cannot_be_indexed(tmp_path) -> None:
    source = tmp_path / "rules.docx"
    source.write_bytes(b"content")
    calls = []

    async def ingest_file(**kwargs):
        calls.append(kwargs["original_filename"])
        raise ConnectionError("the embedding server is not running")

    settings = SimpleNamespace(primary_source_enabled=True, primary_source_path=str(source), primary_source_filename="rules.docx")
    container = SimpleNamespace(
        get_document_manager=lambda: SimpleNamespace(list_documents=list),
        get_ingestion_service=lambda: SimpleNamespace(ingest_file=ingest_file),
    )

    asyncio.run(ensure_primary_source(settings=settings, container=container))
    assert calls == ["rules.docx"]
