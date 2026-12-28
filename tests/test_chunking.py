"""
Tests for the structure-aware chunker.
"""

import pytest
from app.core.interfaces import ParsedDocument, ParsedPage
from app.services.chunking.structure_aware_chunker import StructureAwareChunker


@pytest.fixture
def chunker():
    return StructureAwareChunker(target_tokens=128, max_tokens=256, overlap_ratio=0.1)


@pytest.fixture
def structured_doc():
    markdown = """# Chapter 1: Introduction

This is the introduction section with some content about the document.
It provides an overview of the topics covered.

## Section 1.1: Background

Background information about the subject matter.
This section contains important context.

## Section 1.2: Scope

The scope of this document covers the following areas.
Multiple topics are addressed in subsequent chapters.

# Chapter 2: Policies

## Section 2.1: Attendance

All faculty members must maintain regular attendance.
Absences must be reported to the department head.

## Section 2.2: Leave Policy

Leave requests must be submitted 14 days in advance.
Emergency leave is handled on a case-by-case basis.
"""
    pages = [
        ParsedPage(page_number=1, text="Chapter 1 Introduction content", headings=["Chapter 1: Introduction"]),
        ParsedPage(page_number=2, text="Policies and procedures", headings=["Chapter 2: Policies"]),
    ]
    return ParsedDocument(
        filename="test.pdf",
        pages=pages,
        total_pages=2,
        detected_headings=["Chapter 1: Introduction", "Section 1.1: Background", "Chapter 2: Policies"],
        markdown_content=markdown,
        quality_score=1.0,
    )


@pytest.fixture
def unstructured_doc():
    return ParsedDocument(
        filename="plain.pdf",
        pages=[
            ParsedPage(page_number=1, text="This is a plain text document with no headings or structure. " * 20, headings=[]),
            ParsedPage(page_number=2, text="Second page of plain content. " * 20, headings=[]),
        ],
        total_pages=2,
        detected_headings=[],
        markdown_content="This is a plain text document with no headings or structure. " * 20,
        quality_score=0.8,
    )


def test_structure_aware_chunking_creates_chunks(chunker, structured_doc):
    chunks = chunker.chunk(structured_doc, "doc-001")
    assert len(chunks) > 0


def test_chunks_have_metadata(chunker, structured_doc):
    chunks = chunker.chunk(structured_doc, "doc-001")
    for chunk in chunks:
        assert chunk.document_id == "doc-001"
        assert chunk.document_name == "test.pdf"
        assert chunk.chunk_id.startswith("doc-001_chunk_")
        assert chunk.page_number >= 1


def test_chunks_preserve_headings(chunker, structured_doc):
    chunks = chunker.chunk(structured_doc, "doc-001")
    headings = [c.section_heading for c in chunks if c.section_heading]
    assert len(headings) > 0


def test_unstructured_falls_back_to_pages(chunker, unstructured_doc):
    chunks = chunker.chunk(unstructured_doc, "doc-002")
    assert len(chunks) > 0
    page_numbers = {c.page_number for c in chunks}
    assert page_numbers.issubset({1, 2})


def test_chunk_ids_are_unique(chunker, structured_doc):
    chunks = chunker.chunk(structured_doc, "doc-001")
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "Chunk IDs must be unique"


def test_empty_document_produces_no_chunks(chunker):
    doc = ParsedDocument(
        filename="empty.pdf",
        pages=[],
        total_pages=0,
        markdown_content="",
        quality_score=0.0,
    )
    chunks = chunker.chunk(doc, "doc-empty")
    assert len(chunks) == 0
