"""
Tests for hybrid retrieval fusion and response validation.
"""

import pytest
from app.core.interfaces import Chunk, ScoredChunk
from app.services.retrieval.hybrid_fusion import HybridFusion
from app.services.generation.response_validator import ResponseValidator


@pytest.fixture
def sample_chunks():
    """Create sample chunks for testing."""
    chunks = []
    for i in range(5):
        chunk = Chunk(
            chunk_id=f"chunk_{i}",
            text=f"This is test chunk number {i} with some content about topic {i}.",
            document_id="doc-001",
            document_name="test_doc.pdf",
            page_number=i + 1,
            section_heading=f"Section {i}",
            chunk_index=i,
        )
        chunks.append(chunk)
    return chunks


@pytest.fixture
def fusion():
    return HybridFusion(k=60)


@pytest.fixture
def validator():
    return ResponseValidator()


class TestHybridFusion:

    def test_fuse_combines_results(self, fusion, sample_chunks):
        dense = [ScoredChunk(chunk=sample_chunks[0], score=0.9, source="dense"),
                 ScoredChunk(chunk=sample_chunks[1], score=0.7, source="dense")]
        sparse = [ScoredChunk(chunk=sample_chunks[1], score=5.0, source="sparse"),
                  ScoredChunk(chunk=sample_chunks[2], score=3.0, source="sparse")]

        fused = fusion.fuse(dense, sparse)
        assert len(fused) == 3  # chunk_0, chunk_1, chunk_2

    def test_shared_results_rank_higher(self, fusion, sample_chunks):
        dense = [ScoredChunk(chunk=sample_chunks[0], score=0.9, source="dense"),
                 ScoredChunk(chunk=sample_chunks[1], score=0.7, source="dense")]
        sparse = [ScoredChunk(chunk=sample_chunks[0], score=5.0, source="sparse"),
                  ScoredChunk(chunk=sample_chunks[2], score=3.0, source="sparse")]

        fused = fusion.fuse(dense, sparse)
        # chunk_0 appears in both → should rank highest
        assert fused[0].chunk.chunk_id == "chunk_0"

    def test_fuse_empty_inputs(self, fusion):
        fused = fusion.fuse([], [])
        assert len(fused) == 0

    def test_fuse_single_source(self, fusion, sample_chunks):
        dense = [ScoredChunk(chunk=sample_chunks[0], score=0.9, source="dense")]
        fused = fusion.fuse(dense, [])
        assert len(fused) == 1


class TestResponseValidator:

    def test_detect_insufficient_response(self, validator):
        answer = "The uploaded documents do not contain enough information to answer this question."
        citations, confidence, insufficient, warning = validator.validate(answer, [])
        assert insufficient is True

    def test_extract_citations_from_answer(self, validator, sample_chunks):
        answer = (
            "According to the policy [Source: test_doc.pdf, Page 1], "
            "the requirement is clear [Source: test_doc.pdf, Page 3]."
        )
        used = [ScoredChunk(chunk=c, score=0.8, source="reranked") for c in sample_chunks[:3]]
        citations, confidence, insufficient, warning = validator.validate(answer, used)
        assert len(citations) >= 1
        assert insufficient is False

    def test_confidence_with_good_scores(self, validator, sample_chunks):
        answer = "The policy states that [Source: test_doc.pdf, Page 1] attendance is required."
        used = [ScoredChunk(chunk=sample_chunks[0], score=0.95, source="reranked")]
        citations, confidence, insufficient, warning = validator.validate(answer, used)
        assert confidence.value in ("high", "medium")

    def test_confidence_with_no_chunks(self, validator):
        answer = "Some answer without context."
        citations, confidence, insufficient, warning = validator.validate(answer, [])
        assert confidence.value == "low"
