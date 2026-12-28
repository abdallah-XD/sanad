"""The path from a Word file to the right article, on the invented sample regulation."""

import asyncio
from pathlib import Path

import pytest

from app.schemas.query import QueryRequest
from app.services.chunking.structure_aware_chunker import StructureAwareChunker
from app.services.generation.context_builder import ContextBuilder
from app.services.generation.response_validator import ResponseValidator
from app.services.parsing.arabic_text_utils import legal_synonyms
from app.services.parsing.multi_parser import MultiFormatParser
from app.services.query_engine import QueryEngine
from app.services.retrieval.bm25_retriever import BM25Retriever, light_stem
from app.services.retrieval.chroma_store import ChromaVectorStore
from app.services.retrieval.dense_retriever import DenseRetriever
from app.services.retrieval.hybrid_fusion import HybridFusion

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "sample_regulation.docx"


@pytest.fixture(scope="module")
def chunks():
    return StructureAwareChunker().chunk(MultiFormatParser().parse(str(SAMPLE)), "sample")


@pytest.fixture(scope="module")
def keywords(chunks, tmp_path_factory):
    index = BM25Retriever(str(tmp_path_factory.mktemp("bm25")))
    index.add_chunks(chunks)
    return index


def article(chunks, number):
    return next(c for c in chunks if c.article_number == str(number))


def test_every_article_is_found_once(chunks):
    numbers = [int(c.article_number) for c in chunks if c.article_number]
    assert numbers == list(range(1, 28))


@pytest.mark.parametrize("number, chapter", [(1, "الباب الأول"), (6, "الباب الثاني"), (11, "الباب الثالث"), (18, "الباب الخامس"), (27, "الباب السادس")])
def test_chapter_is_read_from_the_document(chunks, number, chapter):
    assert article(chunks, number).chapter_heading.startswith(chapter)


def test_an_article_stops_before_the_next_chapter(chunks):
    assert "الباب الثاني" not in article(chunks, 5).text


@pytest.mark.parametrize("number, scope", [(8, "procurement"), (24, "sales_leasing"), (26, "general")])
def test_scope_comes_from_the_headings(chunks, number, scope):
    assert article(chunks, number).legal_scope == scope


def test_forms_of_a_word_share_a_stem():
    assert {light_stem(w) for w in ("المورد", "الموردين", "وموردون", "مورد")} == {"مورد"}
    assert light_stem("rag") == "rag"
    assert light_stem("ماء") == "ماء"


def test_question_words_do_not_reach_the_index(keywords):
    assert keywords._tokenize("ما هي ازاي ايه") == []
    assert keywords.retrieve("ايه ده؟") == []


@pytest.mark.parametrize("question, number", [("ما نسبة الضمان النهائي؟", "18"), ("كيف تُباع الأصناف الراكدة؟", "24"), ("ازاي نتفاوض مع الموردين في الممارسة؟", "10")])
def test_keyword_search_finds_the_article(keywords, question, number):
    assert keywords.retrieve(question, top_k=1)[0].chunk.article_number == number


def test_added_synonyms_weigh_less_than_typed_words(keywords):
    question = "ما نسبة الضمان النهائي؟"
    assert legal_synonyms(question)
    assert keywords.retrieve(question, top_k=1, related=legal_synonyms(question))[0].chunk.article_number == "18"


def test_meaning_and_keywords_are_merged(chunks, tmp_path):
    """A question that shares no word with its article is found through the vectors."""
    topics = {"rent": ("تأجير", "استئجار"), "keep": ("تحتفظ", "أرشيف")}

    class TopicVectors:
        is_semantic = True

        async def embed_text(self, text):
            return [1.0 if any(w in text for w in words) else 0.0 for words in topics.values()] + [0.1]

    embedder = TopicVectors()
    store = ChromaVectorStore(persist_directory=str(tmp_path / "vectors"))
    store.add_chunks(
        [c.chunk_id for c in chunks], [asyncio.run(embedder.embed_text(c.text)) for c in chunks], [c.text for c in chunks],
        [{"article_number": c.article_number, "document_id": "sample", "document_name": SAMPLE.name, "page_number": 1} for c in chunks],
    )
    words = BM25Retriever(str(tmp_path / "words"))
    words.add_chunks(chunks)
    question = "أرشيف"
    assert words.retrieve(question) == []
    found = asyncio.run(DenseRetriever(embedder, store).retrieve(question, top_k=3))
    merged = HybridFusion().fuse(found, words.retrieve(question))
    assert merged[0].chunk.article_number == "26"


def test_vector_search_is_skipped_without_a_real_model():
    class HashOnly:
        is_semantic = False

    assert asyncio.run(DenseRetriever(HashOnly(), vector_store=None).retrieve("سؤال")) == []


@pytest.mark.parametrize("question, number", [("مادة 21", "21"), ("ما نسبة الضمان النهائي؟", "18")])
def test_a_missing_key_is_not_reported_as_a_missing_answer(keywords, question, number):
    class NoKey:
        async def generate(self, *args, **kwargs):
            return "Error: API Key is missing in backend/.env file."

    class HashOnly:
        is_semantic = False

    engine = QueryEngine(
        DenseRetriever(HashOnly(), vector_store=None), keywords, HybridFusion(), None,
        ContextBuilder(), NoKey(), ResponseValidator(), enable_reranker=False,
    )
    response = asyncio.run(engine.query(QueryRequest(question=question)))
    assert "API_KEY" in response.answer
    assert not response.insufficient_information
    assert response.used_chunks[0].section_heading.startswith(f"المادة {number}")
