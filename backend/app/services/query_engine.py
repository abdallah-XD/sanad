"""
Query engine — the main RAG pipeline orchestrator.

Coordinates: normalize → exact-article lookup → dense retrieval →
sparse retrieval → RRF fusion → reranking → context building →
LLM generation → response validation → audit logging.

Phase 3b: Full-article retrieval path — when a user asks for a specific
         article, ALL sibling chunks are fetched via direct metadata scan
         (not limited by BM25 scores or vector similarity).

Phase 5: ConfidenceInputs computed here and passed to ResponseValidator.

Phase 6: AuditLogger integration — structured observability without exposing
         raw traces to end users unless debug_rag=True.
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.core.interfaces import (
    EmbeddingProvider,
    VectorStoreProvider,
    LLMProvider,
    RerankerProvider,
    ScoredChunk,
)
from app.schemas.query import QueryRequest, QueryResponse, UsedChunk, RetrievalDebug
from app.schemas.common import ConfidenceLevel
from app.schemas.confidence import ConfidenceInputs
from app.services.parsing.arabic_text_utils import legal_synonyms, normalize_arabic_query
from app.services.retrieval.dense_retriever import DenseRetriever
from app.services.retrieval.bm25_retriever import BM25Retriever
from app.services.retrieval.chroma_store import ChromaVectorStore
from app.services.retrieval.hybrid_fusion import HybridFusion
from app.services.generation.context_builder import ContextBuilder
from app.services.generation.response_validator import ResponseValidator
from app.services.observability.audit_logger import (
    AuditLogger, AuditEntry, build_chunk_traces,
)
from app.prompts.system_prompts import (
    GROUNDED_ANSWER_SYSTEM_PROMPT,
    GROUNDED_ANSWER_USER_PROMPT,
    ARTICLE_ANSWER_SYSTEM_PROMPT,
    ARTICLE_ANSWER_USER_PROMPT,
    FALLBACK_RESPONSE,
)

logger = logging.getLogger(__name__)

# Runtime answer-style preferences, shared with the settings API.
# Kept in a module-level dict so both the query engine and /api/settings
# read/write the same live state without restarts.
_RUNTIME_PREFS: dict = {"answer_detail": "standard", "show_confidence": True}


def get_runtime_prefs() -> dict:
    return _RUNTIME_PREFS


@dataclass
class StreamingContext:
    """Internal state carried between prepare_for_streaming and validate_and_build_response."""
    prompt: str
    system_prompt: str
    final_chunks: list
    query_meta: dict
    ci: object   # ConfidenceInputs
    extracted_article: str | None
    extracted_article_numbers: list
    is_article_query: bool
    exact_article_matched: bool
    partial_coverage_warning: str
    t_start: float
    retrieval_time: float
    dense_results: list = field(default_factory=list)
    sparse_results: list = field(default_factory=list)
    fused_results_for_audit: list = field(default_factory=list)
    total_chunks_for_article: int = 0
    context_chars: int = 0


MODEL_FAILURES = (
    "Error: API Key is missing", "⚠️ API Error", "⚠️ API Request Timed Out", "⚠️ API Connection Error",
    "عفواً، جميع نماذج الذكاء الاصطناعي",
)


def model_failed(answer: str) -> bool:
    """True when the text came from the model client reporting a problem, not from the model."""
    return answer.startswith(MODEL_FAILURES)


def model_failed_response(answer: str, found: list[ScoredChunk]) -> QueryResponse:
    """Say that the model is the problem, and still show the articles the search found."""
    if answer.startswith("Error: API Key is missing"):
        reason = "لم تُكتب إجابة لأن مفتاح نموذج اللغة غير مضاف. أضف API_KEY في ملف backend/.env ثم أعد تشغيل الخادم."
    else:
        reason = "لم تُكتب إجابة لأن نموذج اللغة غير متاح الآن. حاول مرة أخرى بعد قليل."
    headings = list(dict.fromkeys(sc.chunk.section_heading for sc in found if sc.chunk.section_heading))
    listed = "\n\nأقرب المواد إلى سؤالك:\n" + "\n".join(f"- {h}" for h in headings) if headings else ""
    return QueryResponse(
        answer=reason + listed,
        confidence=ConfidenceLevel.LOW,
        insufficient_information=False,
        used_chunks=[
            UsedChunk(
                chunk_id=sc.chunk.chunk_id,
                document_name=sc.chunk.document_name,
                page_number=sc.chunk.page_number,
                section_heading=sc.chunk.section_heading,
                relevance_score=round(sc.score, 4),
                text_preview=sc.chunk.text[:500],
            )
            for sc in found
        ],
        warning="The language model did not answer.",
    )


class QueryEngine:
    """Orchestrates the full RAG query pipeline."""

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        hybrid_fusion: HybridFusion,
        reranker: RerankerProvider | None,
        context_builder: ContextBuilder,
        llm_provider: LLMProvider,
        response_validator: ResponseValidator,
        audit_logger: AuditLogger | None = None,
        debug_rag: bool = False,
        dense_top_k: int = 30,
        sparse_top_k: int = 30,
        rerank_top_k: int = 6,
        enable_reranker: bool = True,
        # Allow injecting ChromaVectorStore directly for exact article lookup
        chroma_store: ChromaVectorStore | None = None,
        primary_source_only: bool = False,
        primary_source_filename: str = "",
    ):
        self._dense = dense_retriever
        self._bm25 = bm25_retriever
        self._chroma = chroma_store  # Optional: used for get_all_for_article()
        self._primary_source_only = primary_source_only
        self._primary_source_filename = Path(primary_source_filename).name if primary_source_filename else ""
        self._fusion = hybrid_fusion
        self._reranker = reranker
        self._ctx_builder = context_builder
        self._llm = llm_provider
        self._validator = response_validator
        self._audit = audit_logger or AuditLogger("./data/audit", enabled=False)
        self._debug_rag = debug_rag
        self._dense_top_k = dense_top_k
        self._sparse_top_k = sparse_top_k
        self._rerank_top_k = rerank_top_k
        self._enable_reranker = enable_reranker and reranker is not None

    def _filter_primary_source(self, results: list[ScoredChunk]) -> list[ScoredChunk]:
        """Keep retrieval grounded in the canonical DOCX when source-only mode is enabled."""
        if not self._primary_source_only or not self._primary_source_filename:
            return results
        return [
            result
            for result in results
            if Path(result.chunk.document_name).name == self._primary_source_filename
        ]

    async def query(self, request: QueryRequest) -> QueryResponse:
        """Execute the full RAG pipeline for a user question.

        Steps:
        1.  Normalize the question
        2.  Extract explicit article-number filter (if any)
        3.  If exact article → fetch ALL sibling chunks directly (no scoring filter)
        4.  Otherwise: Dense + Sparse retrieval with optional filter
        5.  Controlled fallback if exact article not found
        6.  RRF fusion (for non-exact paths)
        7.  Cross-encoder reranking (skipped for exact article queries)
        8.  Compute ConfidenceInputs from retrieval evidence
        9.  Context assembly (article-ordered for article queries)
        10. Grounded LLM generation (article-specific prompt if applicable)
        11. Response validation (receives ConfidenceInputs)
        12. Audit logging
        13. Structured response
        """
        t_start = time.time()
        question = request.question.strip()
        logger.info(f"Processing query: '{question[:100]}'")

        # Build conversation context string from history (if provided)
        conversation_context = self._build_conversation_context(request.conversation_history)

        # ── Query Rewriting: resolve implicit references from history ────────
        # e.g. "وما هي شروطها؟" → "ما هي شروط المادة 62؟" if history mentions art 62
        question = self._rewrite_query_with_context(question, request.conversation_history)
        if question != request.question.strip():
            logger.info(f"Query rewritten via context: '{question[:100]}'")

        audit_entry = self._audit.new_entry(question)

        # ── 1. Level 1: Query Understanding & Intent Classification ─────────
        query_meta = self._analyze_query(question)
        normalized = query_meta["normalized_query"]
        related = query_meta["related_words"]
        extracted_article = query_meta["extracted_article_number"]
        extracted_article_numbers = query_meta.get("extracted_article_numbers", [])
        if extracted_article and not extracted_article_numbers:
            extracted_article_numbers = [extracted_article]
        audit_entry.question_normalized = normalized

        if query_meta["intent"] == "out_of_scope":
            logger.info("Out of scope query detected in Level 1 — returning universal fallback")
            audit_entry.insufficient_information = True
            audit_entry.final_confidence = ConfidenceLevel.LOW.value
            audit_entry.total_time_ms = (time.time() - t_start) * 1000
            self._audit.log(audit_entry)
            return QueryResponse(
                answer=FALLBACK_RESPONSE,
                confidence=ConfidenceLevel.LOW,
                insufficient_information=True,
            )

        exact_article_matched = False
        fallback_used = False
        is_article_query = bool(extracted_article_numbers)

        if extracted_article_numbers:
            audit_entry.extracted_article_filter = extracted_article or extracted_article_numbers[0]
            logger.info(f"Explicit article request detected: مواد {extracted_article_numbers}")

        # ── 3. Exact article path: fetch ALL chunks directly ────────────────
        t_ret = time.time()
        dense_results: list[ScoredChunk] = []
        sparse_results: list[ScoredChunk] = []
        all_article_chunks: list[ScoredChunk] = []
        total_chunks_for_article = 0

        if extracted_article_numbers:
            for art_num in extracted_article_numbers:
                bm25_chunks = self._filter_primary_source(
                    self._bm25.retrieve_all_for_article(art_num)
                )
                if bm25_chunks:
                    all_article_chunks.extend(bm25_chunks)
                    total_chunks_for_article += len(bm25_chunks)
                elif self._chroma is not None:
                    chroma_chunks = self._filter_primary_source(
                        self._chroma.get_all_for_article(art_num)
                    )
                    if chroma_chunks:
                        all_article_chunks.extend(chroma_chunks)
                        total_chunks_for_article += len(chroma_chunks)

            if all_article_chunks:
                exact_article_matched = True
                logger.info(
                    f"Exact article match: مواد {extracted_article_numbers} → "
                    f"{len(all_article_chunks)} chunks from fast-path scan"
                )

        # ── 4. Standard retrieval (semantic + hybrid) if not exact match ────
        if not exact_article_matched:
            filter_dict = {"article_number": extracted_article} if extracted_article else None
            dense_results = self._filter_primary_source(await self._dense.retrieve(
                normalized, top_k=self._dense_top_k, filter_dict=filter_dict
            ))
            sparse_results = self._filter_primary_source(self._bm25.retrieve(
                normalized, top_k=self._sparse_top_k, filter_dict=filter_dict, related=related
            ))

            # ── 5. Controlled fallback if exact article still empty ─────────
            if extracted_article and not dense_results and not sparse_results:
                logger.warning(
                    f"No chunks found for مادة {extracted_article} via retrieval — "
                    "trying normalized number retry."
                )
                # Retry 1: normalize Eastern Arabic digits
                norm_num = self._normalize_article_number(extracted_article)
                if norm_num != extracted_article:
                    filter_dict = {"article_number": norm_num}
                    dense_results = self._filter_primary_source(await self._dense.retrieve(
                        normalized, top_k=self._dense_top_k, filter_dict=filter_dict
                    ))
                    sparse_results = self._filter_primary_source(self._bm25.retrieve(
                        normalized, top_k=self._sparse_top_k, filter_dict=filter_dict, related=related
                    ))

                # Retry 2: limited semantic search (no article filter)
                if not dense_results and not sparse_results:
                    logger.warning("Normalized retry also empty — falling back to limited semantic search.")
                    dense_results = self._filter_primary_source(
                        await self._dense.retrieve(normalized, top_k=10)
                    )
                    sparse_results = self._filter_primary_source(
                        self._bm25.retrieve(normalized, top_k=10, related=related)
                    )
                    fallback_used = True

        retrieval_time = (time.time() - t_ret) * 1000

        # ── 6. Level 2: Hybrid Fusion, Scope Isolation & Parent/Child ───────
        if exact_article_matched:
            # Resolve child chunks to parent article chunk first
            resolved_article_chunks = self._resolve_to_parent_chunks(all_article_chunks)

            # Context narrowing: check if the parent articles reference any external articles directly (e.g. Art 78 referencing Art 94)
            # We ONLY allow the requested parent articles + directly referenced articles in the final context!
            referenced_art_nums = set()
            import re
            for sc in resolved_article_chunks:
                refs = re.findall(r"(?:المادة|مادة)\s*\(?\s*([\d٠-٩]+)\s*\)?", sc.chunk.text)
                for r in refs:
                    norm_r = self._normalize_article_number(r)
                    if norm_r not in extracted_article_numbers:
                        referenced_art_nums.add(norm_r)

            # Retrieve directly referenced articles if any (limited to top 2 referenced articles to prevent noise)
            for ref_num in list(referenced_art_nums)[:2]:
                ref_chunks = self._filter_primary_source(
                    self._bm25.retrieve_all_for_article(ref_num)
                )
                if ref_chunks:
                    resolved_ref_chunks = self._resolve_to_parent_chunks(ref_chunks)
                    resolved_article_chunks.extend(resolved_ref_chunks[:1]) # add parent only

            final_chunks = resolved_article_chunks
        else:
            fused_results = self._fusion.fuse(dense_results, sparse_results)

            # Scope Isolation: filter out contradictory chapters unless comparison
            if query_meta["intent"] != "comparison" and query_meta["legal_scope"] in ["procurement", "sales_leasing"]:
                fused_results = [
                    sc for sc in fused_results
                    if sc.chunk.legal_scope in [query_meta["legal_scope"], "general", ""]
                ]

            if self._enable_reranker and fused_results:
                candidates = fused_results[:20]  # Optimized from 50 to 20 for 2.5x speedup
                final_chunks = self._reranker.rerank(normalized, candidates, top_k=self._rerank_top_k)
            else:
                final_chunks = fused_results[: self._rerank_top_k]

            # Parent/Child Resolution: replace child clause chunks with parent article
            final_chunks = self._resolve_to_parent_chunks(final_chunks)

        # For audit/debug tracking of non-exact path
        if not exact_article_matched:
            fused_results_for_audit = self._fusion.fuse(dense_results, sparse_results) if dense_results or sparse_results else []
        else:
            fused_results_for_audit = all_article_chunks

        # ── Handle empty or low-relevance results ─────────────────────────────
        if not final_chunks or (not exact_article_matched and self._enable_reranker and final_chunks[0].score < 0.05):
            logger.info("No relevant chunks retrieved — returning insufficient information response")
            audit_entry.insufficient_information = True
            audit_entry.final_confidence = ConfidenceLevel.LOW.value
            audit_entry.total_time_ms = (time.time() - t_start) * 1000
            self._audit.log(audit_entry)
            return QueryResponse(
                answer=FALLBACK_RESPONSE,
                confidence=ConfidenceLevel.LOW,
                insufficient_information=True,
            )

        # ── 8. Compute ConfidenceInputs ──────────────────────────────────────
        ci = self._compute_confidence_inputs(
            final_chunks=final_chunks,
            exact_article_matched=exact_article_matched,
            extracted_article=extracted_article,
            total_chunks_for_article=total_chunks_for_article,
            fallback_used=fallback_used,
        )

        # Partial coverage warning for exact article queries
        partial_coverage_warning = ""
        if exact_article_matched and total_chunks_for_article > 0:
            retrieved_count = len([
                sc for sc in final_chunks
                if sc.chunk.article_number in extracted_article_numbers
            ])
            if retrieved_count < total_chunks_for_article:
                partial_coverage_warning = (
                    f"تنبيه: تم استرداد {retrieved_count} من أصل {total_chunks_for_article} "
                    f"أجزاء المادة. قد لا تكون الإجابة شاملة لكامل المادة."
                )

        # ── 9. Build context ─────────────────────────────────────────────────
        context = self._ctx_builder.build(
            final_chunks,
            is_article_query=is_article_query,
            article_number=extracted_article,
        )

        # ── 10. Level 3: Grounded Answer Construction ───────────────────────
        t_gen = time.time()
        if is_article_query and exact_article_matched and query_meta.get("intent") == "article":
            prompt = ARTICLE_ANSWER_USER_PROMPT.format(
                article_number=extracted_article or (extracted_article_numbers[0] if extracted_article_numbers else ""),
                context=context,
                question=question,
            )
            if conversation_context:
                prompt = f"{conversation_context}\n\n{prompt}"
            answer = await self._llm.generate(prompt, system_prompt=ARTICLE_ANSWER_SYSTEM_PROMPT)
        else:
            target_focus = query_meta.get("target_focus", "procedural_cases")
            detail = get_runtime_prefs().get("answer_detail", "standard")
            if detail == "concise":
                style_directive = (
                    "أسلوب الإجابة المطلوب: موجز. اكتب [الرد المباشر] في سطرين كحد أقصى، ثم المواد المستند إليها فقط. "
                    "اقتبس النص الحرفي الداعم للرد المباشر دون شرح مطول، واحذف قسمي الشرح الموسع والإحالات إلا عند الضرورة القصوى."
                )
            elif detail == "detailed":
                style_directive = (
                    "أسلوب الإجابة المطلوب: تفصيلي موسع. بعد الهيكل المعتمد، أضف في الشرح: جميع البنود والاستثناءات والقيود الواردة "
                    "في المواد المستند إليها بنداً بنداً، مع توضيح العلاقة بينها وبين المواد الأخرى ذات الصلة الواردة في السياق، "
                    "وأمثلة تطبيقية مأخوذة من نص اللائحة نفسها."
                )
            else:
                style_directive = ""
            enhanced_question = f"{question}\n\n[تنبيه النظام: التركيز المطلوب هو '{target_focus}'. يجب الالتزام بالبنية المؤسسية (الإجابة المباشرة، المواد، الاستثناءات، ما لم يرد باللائحة). إذا كان السؤال يسأل عن أرقام أو حدود مالية بينما اللائحة تذكر حالات فقط، يجب النص صراحة على أن اللائحة تحيل للخارج ولا تتضمن أرقام الحدود المالية.]{(' ' + style_directive) if style_directive else ''}"
            prompt = GROUNDED_ANSWER_USER_PROMPT.format(context=context, question=enhanced_question)
            if conversation_context:
                prompt = f"{conversation_context}\n\n{prompt}"
            answer = await self._llm.generate(prompt, system_prompt=GROUNDED_ANSWER_SYSTEM_PROMPT)
        generation_time = (time.time() - t_gen) * 1000

        # A model that could not answer is not a document without an answer
        if model_failed(answer):
            logger.error(f"The language model did not answer: {answer}")
            return model_failed_response(answer, final_chunks)

        # Append partial coverage warning to answer if applicable
        if partial_coverage_warning:
            answer = f"{answer}\n\n{partial_coverage_warning}"

        # ── 11. Level 4: Verification Gate (Judge & Rules) ───────────────────
        citations, confidence, insufficient, warning = self._validator.validate(
            answer, final_chunks, confidence_inputs=ci
        )
        rule_ok, rule_warning = self._validator.verify_rules(answer, final_chunks, query_meta=query_meta)
        if not rule_ok and not insufficient:
            logger.warning(f"Level 4 Verification Gate tripped: {rule_warning}. Triggering conservative fallback.")
            warning = rule_warning
            if "Out of scope" in str(rule_warning):
                answer = FALLBACK_RESPONSE
                insufficient = True
                confidence = ConfidenceLevel.LOW
            else:
                retry_prompt = f"{prompt}\n\n[تحذير بوابة التفتيش: الإجابة السابقة تم رفضها بسبب: {rule_warning}. أعد الإجابة بدقة بالغة مع عدم ذكر أي أرقام غير موجودة في النص وذكر رقم المادة المستند إليها بوضوح، وإلا أجب بـ: {FALLBACK_RESPONSE}]"
                answer = await self._llm.generate(retry_prompt, system_prompt=GROUNDED_ANSWER_SYSTEM_PROMPT)
                if answer.startswith("⚠️ API Error") or "Rate Limit" in answer or "Quota Exceeded" in answer or "Timed Out" in answer or "API Connection Error" in answer:
                    return QueryResponse(
                        answer=f"عفواً، حدث ضغط مؤقت على مزود خدمة الذكاء الاصطناعي (LLM API Rate Limit / Quota Exceeded). يرجى المحاولة مرة أخرى بعد ثوانٍ قليلة.\n\n[تفاصيل الخطأ: {answer}]",
                        confidence=ConfidenceLevel.LOW,
                        insufficient_information=False,
                        warning="LLM API Rate Limit encountered during retry.",
                    )
                rule_ok_2, rule_warning_2 = self._validator.verify_rules(answer, final_chunks, query_meta=query_meta)
                if not rule_ok_2:
                    answer = FALLBACK_RESPONSE
                    insufficient = True
                    confidence = ConfidenceLevel.LOW
                else:
                    citations, confidence, insufficient, warning = self._validator.validate(answer, final_chunks, confidence_inputs=ci)

        # ── 12. Build audit record ────────────────────────────────────────────
        total_time = (time.time() - t_start) * 1000
        audit_entry.dense_hits = len(dense_results)
        audit_entry.sparse_hits = len(sparse_results)
        audit_entry.fused_hits = len(fused_results_for_audit)
        audit_entry.reranked_hits = len(final_chunks)
        audit_entry.top_chunks = build_chunk_traces(final_chunks)
        audit_entry.context_chars = len(context)
        audit_entry.confidence_inputs = {
            "exact_article_matched": ci.exact_article_matched,
            "avg_rerank_score": round(ci.avg_rerank_score, 4),
            "top_rerank_score": round(ci.top_rerank_score, 4),
            "avg_ocr_confidence": round(ci.avg_ocr_confidence, 4),
            "min_ocr_confidence": round(ci.min_ocr_confidence, 4),
            "coverage_ratio": round(ci.coverage_ratio, 4),
            "has_explicit_citations": ci.has_explicit_citations,
            "citation_grounding_ratio": round(ci.citation_grounding_ratio, 4),
            "answer_length": ci.answer_length,
            "fallback_used": fallback_used,
            "total_chunks_for_article": total_chunks_for_article,
        }
        audit_entry.final_confidence = confidence.value
        audit_entry.citations_count = len(citations)
        audit_entry.has_explicit_citations = ci.has_explicit_citations
        audit_entry.answer_length = len(answer)
        audit_entry.insufficient_information = insufficient
        audit_entry.warning = warning
        audit_entry.retrieval_time_ms = round(retrieval_time, 1)
        audit_entry.generation_time_ms = round(generation_time, 1)
        audit_entry.total_time_ms = round(total_time, 1)

        self._audit.log(audit_entry)

        logger.info(
            f"Query completed in {total_time:.0f}ms "
            f"(retrieval={retrieval_time:.0f}ms, generation={generation_time:.0f}ms, "
            f"confidence={confidence.value}, exact_match={exact_article_matched}, "
            f"chunks={len(final_chunks)})"
        )

        # ── 13. Structured response ───────────────────────────────────────────
        used_chunks = [
            UsedChunk(
                chunk_id=sc.chunk.chunk_id,
                document_name=sc.chunk.document_name,
                page_number=sc.chunk.page_number,
                section_heading=sc.chunk.section_heading,
                relevance_score=round(sc.score, 4),
                text_preview=sc.chunk.text[:500],
            )
            for sc in final_chunks
        ]

        retrieval_debug = None
        if request.include_debug or self._debug_rag:
            retrieval_debug = RetrievalDebug(
                dense_results_count=len(dense_results),
                sparse_results_count=len(sparse_results),
                fused_results_count=len(fused_results_for_audit),
                reranked_results_count=len(final_chunks),
                top_rerank_score=final_chunks[0].score if final_chunks else 0.0,
                retrieval_time_ms=round(retrieval_time, 1),
                generation_time_ms=round(generation_time, 1),
                top_chunk_scores=[round(sc.score, 4) for sc in final_chunks] if self._debug_rag else [],
                extracted_article_filter=extracted_article if self._debug_rag else None,
                avg_rerank_score=round(ci.avg_rerank_score, 4) if self._debug_rag else 0.0,
                avg_ocr_confidence=round(ci.avg_ocr_confidence, 4) if self._debug_rag else 0.0,
                confidence_exact_match=ci.exact_article_matched if self._debug_rag else False,
                confidence_has_explicit_citations=ci.has_explicit_citations if self._debug_rag else False,
                confidence_citation_grounding_ratio=round(ci.citation_grounding_ratio, 4) if self._debug_rag else 0.0,
            )

        debug_trace = None
        if self._debug_rag:
            debug_trace = self._audit.entry_to_debug_trace(audit_entry)

        return QueryResponse(
            answer=answer,
            citations=citations,
            confidence=confidence,
            insufficient_information=insufficient,
            used_chunks=used_chunks,
            warning=warning,
            retrieval_debug=retrieval_debug,
            debug_trace=debug_trace,
        )

    # ── Confidence computation ───────────────────────────────────────────────

    def _compute_confidence_inputs(
        self,
        final_chunks: list[ScoredChunk],
        exact_article_matched: bool,
        extracted_article: str | None,
        total_chunks_for_article: int = 0,
        fallback_used: bool = False,
    ) -> ConfidenceInputs:
        """Build ConfidenceInputs from retrieval evidence, before generation."""
        scores = [sc.score for sc in final_chunks]
        if not self._enable_reranker and scores and max(scores) <= 0.05:
            # Normalize RRF scores (max possible ~0.0333) to [0, 1] range for confidence assessment
            scores = [min(1.0, s * 30.0) for s in scores]
        # For exact article matches, score is always 1.0 (structural, not similarity)
        # Use ocr_confidence as quality proxy instead
        ocr_vals = [sc.chunk.ocr_confidence for sc in final_chunks if sc.chunk.ocr_confidence > 0]

        avg_score = sum(scores) / len(scores) if scores else 0.0
        top_score = max(scores) if scores else 0.0
        # If exact match path, scores are all 1.0 — use retrieval count as proxy
        if exact_article_matched:
            avg_score = min(1.0, len(final_chunks) / max(total_chunks_for_article, 1))

        avg_ocr = sum(ocr_vals) / len(ocr_vals) if ocr_vals else 1.0
        min_ocr = min(ocr_vals) if ocr_vals else 1.0

        # Coverage: fraction of expected article chunks actually retrieved
        if extracted_article and exact_article_matched and total_chunks_for_article > 0:
            matching = sum(
                1 for sc in final_chunks
                if sc.chunk.article_number == extracted_article
            )
            coverage = matching / total_chunks_for_article
        elif extracted_article and not exact_article_matched:
            coverage = 0.3 if not fallback_used else 0.1
        else:
            coverage = 1.0 if final_chunks else 0.0

        return ConfidenceInputs(
            exact_article_matched=exact_article_matched,
            avg_rerank_score=avg_score,
            top_rerank_score=top_score,
            avg_ocr_confidence=avg_ocr,
            min_ocr_confidence=min_ocr,
            coverage_ratio=coverage,
            used_chunk_count=len(final_chunks),
            has_explicit_citations=False,
            citation_grounding_ratio=0.0,
            answer_length=0,
        )

    # ── Static helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _normalize_query(question: str) -> str:
        """One spelling per letter, so a question and the document match."""
        return normalize_arabic_query(question)

    @staticmethod
    def _normalize_article_number(num: str) -> str:
        """Convert Eastern Arabic digits to Western in an article number string."""
        mapping = {'٠': '0', '١': '1', '٢': '2', '٣': '3', '٤': '4',
                   '٥': '5', '٦': '6', '٧': '7', '٨': '8', '٩': '9'}
        return "".join(mapping.get(c, c) for c in num)

    @staticmethod
    def _extract_article_filter(question: str) -> str | None:
        """
        Extract article number from query for exact matching.

        Matches patterns:
          - المادة 62
          - مادة رقم 40
          - المادة (40)
          - هات المادة 7
          - مادة ٦٢  (Eastern Arabic digits)
          - ما هي المادة 15
          - اشرح المادة الخامسة عشرة  (NOT handled — ordinals deferred to future)
        """
        import re
        pattern = re.compile(
            r"(?:هات|اشرح|ماهي|ما\s*هي|نص|وضح|اذكر|اعطني|أعطني|بين)?"
            r"\s*(?:ال)?مادة\s*(?:رقم)?\s*\(?\s*([\d٠-٩]+)\s*\)?",
            re.IGNORECASE,
        )
        match = pattern.search(question)
        if match:
            raw_num = match.group(1)
            mapping = {'٠': '0', '١': '1', '٢': '2', '٣': '3', '٤': '4',
                       '٥': '5', '٦': '6', '٧': '7', '٨': '8', '٩': '9'}
            return "".join(mapping.get(c, c) for c in raw_num)
        return None

    @staticmethod
    def _extract_article_numbers(question: str) -> list[str]:
        """
        Extract one or more article numbers from query.
        Handles: 'مادة 78', 'المادة (35)', 'ماده 50 و 40', 'المادة 10 والمادة 11', etc.
        """
        import re
        if not re.search(r"(?:ال)?ماد[ةه]", question):
            return []

        results = []
        mapping = {'٠': '0', '١': '1', '٢': '2', '٣': '3', '٤': '4',
                   '٥': '5', '٦': '6', '٧': '7', '٨': '8', '٩': '9'}

        tokens = re.split(r"\s+|[،,]", question)
        in_article_ctx = False
        for token in tokens:
            clean_token = re.sub(r"[^\w\d٠-٩]", "", token)
            if any(clean_token.startswith(kw) for kw in ["مادة", "المادة", "ماده", "الماده"]):
                in_article_ctx = True
                nums = re.findall(r"[\d٠-٩]+", token)
                for n in nums:
                    norm_n = "".join(mapping.get(c, c) for c in n)
                    if norm_n not in results and len(norm_n) <= 3:
                        results.append(norm_n)
            elif in_article_ctx:
                nums = re.findall(r"[\d٠-٩]+", token)
                if nums:
                    for n in nums:
                        norm_n = "".join(mapping.get(c, c) for c in n)
                        if norm_n not in results and len(norm_n) <= 3:
                            results.append(norm_n)
                elif not any(clean_token.startswith(w) for w in ["و", "أو", "من", "رقم", "في", "لائحة", "اللائحة", "شرح", "نص"]):
                    pass
        return results

    def _analyze_query(self, question: str) -> dict:
        """Level 1: Query Understanding & Intent Classification.

        Handles formal Arabic, Egyptian colloquial, and shorthand questions.
        Uses conservative out-of-scope detection — only truly personal/unrelated
        questions are rejected (not company-related questions).
        """
        normalized = self._normalize_query(question)
        extracted_art_nums = self._extract_article_numbers(question)
        extracted_art = extracted_art_nums[0] if extracted_art_nums else self._extract_article_filter(question)
        if extracted_art and not extracted_art_nums:
            extracted_art_nums = [extracted_art]
        q_lower = question.lower()

        # ── Egyptian / colloquial Arabic normalization for intent detection ────
        # Map common colloquial expressions to their formal equivalents for matching
        colloquial_map = {
            "ازاي": "كيف",
            "إزاي": "كيف",
            "ايه": "ما",
            "إيه": "ما",
            "مين": "من",
            "بتاع": "خاص",
            "بيعمل": "يقوم",
            "هيعمل": "سيقوم",
            "ممكن": "يجوز",
            "مش": "لا",
            "مش ممكن": "لا يجوز",
            "كمان": "أيضاً",
            "بقى": "إذن",
            "يعني": "أي",
        }
        q_normalized_for_intent = q_lower
        for colloquial, formal in colloquial_map.items():
            q_normalized_for_intent = q_normalized_for_intent.replace(colloquial, formal)

        # ── Intent Detection (conservative — prefer explanation over out_of_scope) ──
        intent = "explanation"

        # Only truly out-of-scope personal questions (NOT company operations)
        personal_oos_keywords = [
            "إجازة سنوية", "إجازة مرضية", "إجازات العاملين",
            "مرتبات", "راتب", "حوافز مالية", "تأمين صحي", "توظيف جديد",
            "ترقية وظيفية", "فصل موظف", "استقالة", "معاش",
        ]
        # Company operations are NOT out of scope even if they use personal pronouns
        is_personal_oos = any(kw in q_lower for kw in personal_oos_keywords) and not any(
            kw in q_lower for kw in [
                "شراء", "بيع", "عقد", "تعاقد", "مناقصة", "ممارسة", "لجنة",
                "مادة", "لائحة", "مشتريات", "تأجير", "موردين", "مقاولين",
            ]
        )

        if is_personal_oos:
            intent = "out_of_scope"
        elif any(kw in q_normalized_for_intent for kw in ["تعريف", "ما معنى", "ما المقصود", "عرف", "definition"]):
            intent = "definition"
        elif extracted_art_nums and any(kw in q_lower for kw in [
            "شرح", "اشرح", "وضح", "تفاصيل", "نص وشرح", "فسر", "explain",
        ]):
            intent = "article_explanation"
        elif extracted_art_nums and (len(extracted_art_nums) > 1 or len(q_lower.split()) <= 6):
            if len(extracted_art_nums) == 1 and not any(w in q_lower for w in ["شرح", "اشرح", "وضح"]):
                intent = "article"
            else:
                intent = "article_explanation"
        elif any(kw in q_lower for kw in ["قارن", "الفرق بين", "مقارنة", "مقابل", "بالمقارنة"]):
            intent = "comparison"
        elif any(kw in q_normalized_for_intent for kw in [
            "هل يجوز", "هل يمكن", "من يحق", "ما الحكم", "صلاحية",
            "يجوز", "يمكن", "مسموح", "ممنوع",
        ]):
            intent = "permission"
        elif any(kw in q_normalized_for_intent for kw in [
            "خطوات", "كيف", "إجراءات", "شروط", "أحكام", "كيفية", "طريقة",
        ]):
            intent = "procedural"

        if len(extracted_art_nums) > 1:
            normalized = f"نص وشرح المادة {' والمادة '.join(extracted_art_nums)} من اللائحة: {normalized}"

        # ── Scope Detection ──────────────────────────────────────────────────
        scope = "general"
        if any(kw in q_lower for kw in [
            "شراء", "مشتريات", "مناقصة", "ممارسة", "أمر مباشر",
            "مقاولين", "موردين", "تكليف بالأعمال", "عطاءات", "تفاوض",
        ]):
            scope = "procurement"
        elif any(kw in q_lower for kw in [
            "بيع", "تأجير", "تخريد", "مزايدة", "تكهين", "أصول",
            "تصرف في", "استغلال الأصول",
        ]):
            scope = "sales_leasing"

        # ── Target Focus Detection ───────────────────────────────────────────
        focus = "procedural_cases"
        if any(kw in q_lower for kw in [
            "ألف", "مليون", "جنيه", "حدود مالية", "نصاب", "كام",
            "مبلغ", "صلاحيات مالية", "أرقام", "حد أقصى", "حد أدنى",
        ]):
            focus = "financial_limits"

        return {
            "normalized_query": normalized,
            "related_words": legal_synonyms(question),
            "intent": intent,
            "legal_scope": scope,
            "extracted_article_number": extracted_art,
            "extracted_article_numbers": extracted_art_nums,
            "target_focus": focus,
        }

    def _resolve_to_parent_chunks(self, chunks: list[ScoredChunk]) -> list[ScoredChunk]:
        """Level 2: Replace child clause chunks with their full parent article chunk."""
        resolved: list[ScoredChunk] = []
        seen_ids: set[str] = set()
        for sc in chunks:
            if sc.chunk.chunk_id in seen_ids:
                continue
            if sc.chunk.chunk_level == "parent_article" or not sc.chunk.parent_id:
                resolved.append(sc)
                seen_ids.add(sc.chunk.chunk_id)
            else:
                parent_id = sc.chunk.parent_id
                if parent_id in seen_ids:
                    continue
                parent_chunk = None
                if hasattr(self._bm25, "_chunks") and isinstance(self._bm25._chunks, list):
                    for c in self._bm25._chunks:
                        if c.chunk_id == parent_id:
                            parent_chunk = c
                            break
                if parent_chunk:
                    resolved.append(ScoredChunk(chunk=parent_chunk, score=sc.score, source=f"parent({sc.source})"))
                    seen_ids.add(parent_id)
                else:
                    resolved.append(sc)
                    seen_ids.add(sc.chunk.chunk_id)
        return resolved

    @staticmethod
    def _rewrite_query_with_context(question: str, history: list) -> str:
        """Rewrite a follow-up question by resolving implicit references from history.

        Detects Arabic/Egyptian follow-up patterns like:
        - "وما هي شروطها؟"  (its conditions)
        - "هل هي مطلوبة؟"   (is it required?)
        - "اشرحها أكثر"     (explain it more)
        - "كمان؟" / "وأيضاً"  (and also?)
        - "وما هو استثناؤها" (its exceptions)

        When detected, extracts the article number or topic from the most
        recent user/assistant turn and injects it into the question so that
        retrieval can find the right document.

        Returns:
            Rewritten question (or original if no rewrite needed).
        """
        import re

        if not history:
            return question

        # ── Pronoun / follow-up indicators ──────────────────────────────────
        # IMPORTANT: kept deliberately narrow. Over-matching here caused every
        # new question containing "ما هي" to be treated as a follow-up to the
        # PREVIOUS question and polluted with the earlier article reference.
        FOLLOWUP_PATTERNS = [
            # Attached possessive pronouns on nouns: شروطها / التزاماتهم / بنودها
            # (bare ه intentionally excluded — it matched far too many words)
            r"\b\w+(?:ها|هم|هن|هما)\b",
            # Demonstratives used as references: هذه المادة / هذا النص
            r"\bهذ[هاو]\b",
            # Explicit continuation markers: "وما ...", "وكمان ...", "ثم ..."
            r"^(?:و|ثم|أيضاً|كمان|برضه|وأيضاً|وكمان|وبرضه)\s",
        ]

        is_followup = len(question.split()) <= 8 and any(
            re.search(p, question) for p in FOLLOWUP_PATTERNS
        )

        # If the question already anchors itself to its own article number,
        # never inject references from the conversation history.
        if is_followup and re.search(r"(?:ال)?ماد[ةه]\s*(?:رقم)?\s*\(?\s*[\d٠-٩]+", question):
            return question

        if not is_followup:
            return question

        # ── Extract article number from most recent history ──────────────────
        mapping = {'٠':'0','١':'1','٢':'2','٣':'3','٤':'4','٥':'5','٦':'6','٧':'7','٨':'8','٩':'9'}
        art_pattern = re.compile(r"(?:ال)?ماد[ةه]\s*(?:رقم)?\s*\(?\s*([\d٠-٩]+)\s*\)?")

        extracted_article: str | None = None
        extracted_topic: str | None = None

        # Search from most recent to oldest
        for turn in reversed(history):
            m = art_pattern.search(turn.content)
            if m:
                raw = m.group(1)
                extracted_article = "".join(mapping.get(c, c) for c in raw)
                break

            # Fallback: extract a meaningful topic keyword from the last user question
            if turn.role == "user" and not extracted_topic:
                # Take first meaningful noun phrase (up to 4 words)
                words = [w for w in turn.content.split() if len(w) > 2]
                if words:
                    extracted_topic = " ".join(words[:4])

        # ── Rewrite the question ─────────────────────────────────────────────
        if extracted_article:
            # Replace attached pronouns with "المادة X"
            rewritten = re.sub(
                r"(\w+)(ها|ه|هم|هن|هما)\b",
                lambda m: f"{m.group(1)} المادة {extracted_article}",
                question,
            )
            # If no pronoun substitution happened, prepend article reference
            if rewritten == question:
                rewritten = f"{question} (بخصوص المادة {extracted_article})"
            return rewritten

        if extracted_topic:
            return f"{question} (بخصوص: {extracted_topic})"

        return question

    @staticmethod
    def _build_conversation_context(history: list) -> str:
        """Build a conversation context block from recent chat history.

        Formats the last N turns into a readable block that is prepended
        to the LLM prompt so the model can resolve references like
        'شروطها', 'هذه المادة', 'الحالة السابقة', etc.

        Args:
            history: List of ConversationTurn objects (role + content).

        Returns:
            A formatted Arabic context string, or empty string if no history.
        """
        if not history:
            return ""

        lines = ["[سياق المحادثة السابقة — استخدمه فقط لفهم الضمائر والمراجع الغامضة في السؤال الحالي (مثل: شروطها، هذه المادة). السؤال الحالي وحده هو المطلوب الإجابة عليه. لا تكرر ولا تجب على أي أسئلة سابقة:]"]
        for turn in history:
            role_label = "المستخدم" if turn.role == "user" else "المساعد"
            # Truncate long assistant answers to keep prompt size reasonable
            content = turn.content
            if turn.role == "assistant" and len(content) > 600:
                content = content[:600] + "...[مختصر]"
            lines.append(f"{role_label}: {content}")
        lines.append("[نهاية السياق]")
        return "\n".join(lines)

    # ── Streaming helpers ─────────────────────────────────────────────────────

    async def prepare_for_streaming(
        self, request: QueryRequest
    ) -> tuple["StreamingContext | None", "QueryResponse | None"]:
        """Run retrieval + context steps (1-9) and return a StreamingContext.

        Returns:
            (ctx, None)       — normal path: caller should stream generation.
            (None, response)  — early-return path (out-of-scope, no chunks, etc.).
        """
        import re
        t_start = time.time()
        question = request.question.strip()
        conversation_context = self._build_conversation_context(request.conversation_history)

        # ── Query Rewriting: resolve implicit references from history ────────
        question = self._rewrite_query_with_context(question, request.conversation_history)
        if question != request.question.strip():
            logger.info(f"[Stream] Query rewritten via context: '{question[:100]}'")

        query_meta = self._analyze_query(question)
        normalized = query_meta["normalized_query"]
        related = query_meta["related_words"]
        extracted_article = query_meta["extracted_article_number"]
        extracted_article_numbers = query_meta.get("extracted_article_numbers", [])
        if extracted_article and not extracted_article_numbers:
            extracted_article_numbers = [extracted_article]

        if query_meta["intent"] == "out_of_scope":
            return None, QueryResponse(
                answer=FALLBACK_RESPONSE,
                confidence=ConfidenceLevel.LOW,
                insufficient_information=True,
            )

        exact_article_matched = False
        fallback_used = False
        is_article_query = bool(extracted_article_numbers)

        t_ret = time.time()
        dense_results: list[ScoredChunk] = []
        sparse_results: list[ScoredChunk] = []
        fused_results_for_audit: list[ScoredChunk] = []
        all_article_chunks: list[ScoredChunk] = []
        total_chunks_for_article = 0

        if extracted_article_numbers:
            for art_num in extracted_article_numbers:
                bm25_chunks = self._filter_primary_source(
                    self._bm25.retrieve_all_for_article(art_num)
                )
                if bm25_chunks:
                    all_article_chunks.extend(bm25_chunks)
                    total_chunks_for_article += len(bm25_chunks)
                elif self._chroma is not None:
                    chroma_chunks = self._filter_primary_source(
                        self._chroma.get_all_for_article(art_num)
                    )
                    if chroma_chunks:
                        all_article_chunks.extend(chroma_chunks)
                        total_chunks_for_article += len(chroma_chunks)
            if all_article_chunks:
                exact_article_matched = True

        if not exact_article_matched:
            filter_dict = {"article_number": extracted_article} if extracted_article else None
            dense_results = self._filter_primary_source(await self._dense.retrieve(normalized, top_k=self._dense_top_k, filter_dict=filter_dict))
            sparse_results = self._filter_primary_source(self._bm25.retrieve(normalized, top_k=self._sparse_top_k, filter_dict=filter_dict, related=related))
            if extracted_article and not dense_results and not sparse_results:
                norm_num = self._normalize_article_number(extracted_article)
                if norm_num != extracted_article:
                    dense_results = self._filter_primary_source(await self._dense.retrieve(normalized, top_k=self._dense_top_k, filter_dict={"article_number": norm_num}))
                    sparse_results = self._filter_primary_source(self._bm25.retrieve(normalized, top_k=self._sparse_top_k, filter_dict={"article_number": norm_num}, related=related))
                if not dense_results and not sparse_results:
                    dense_results = self._filter_primary_source(
                        await self._dense.retrieve(normalized, top_k=10)
                    )
                    sparse_results = self._filter_primary_source(
                        self._bm25.retrieve(normalized, top_k=10, related=related)
                    )
                    fallback_used = True

        retrieval_time = (time.time() - t_ret) * 1000

        if exact_article_matched:
            resolved = self._resolve_to_parent_chunks(all_article_chunks)
            referenced_art_nums: set[str] = set()
            for sc in resolved:
                refs = re.findall(r"(?:المادة|مادة)\s*\(?\s*([\d٠-٩]+)\s*\)?", sc.chunk.text)
                for r in refs:
                    norm_r = self._normalize_article_number(r)
                    if norm_r not in extracted_article_numbers:
                        referenced_art_nums.add(norm_r)
            for ref_num in list(referenced_art_nums)[:2]:
                ref_chunks = self._filter_primary_source(
                    self._bm25.retrieve_all_for_article(ref_num)
                )
                if ref_chunks:
                    resolved.extend(self._resolve_to_parent_chunks(ref_chunks)[:1])
            final_chunks = resolved
            fused_results_for_audit = all_article_chunks
        else:
            fused = self._fusion.fuse(dense_results, sparse_results)
            if query_meta["intent"] != "comparison" and query_meta["legal_scope"] in ["procurement", "sales_leasing"]:
                fused = [sc for sc in fused if sc.chunk.legal_scope in [query_meta["legal_scope"], "general", ""]]
            if self._enable_reranker and fused:
                final_chunks = self._reranker.rerank(normalized, fused[:20], top_k=self._rerank_top_k)
            else:
                final_chunks = fused[:self._rerank_top_k]
            final_chunks = self._resolve_to_parent_chunks(final_chunks)
            fused_results_for_audit = self._fusion.fuse(dense_results, sparse_results) if dense_results or sparse_results else []

        if not final_chunks or (not exact_article_matched and self._enable_reranker and final_chunks[0].score < 0.05):
            return None, QueryResponse(
                answer=FALLBACK_RESPONSE,
                confidence=ConfidenceLevel.LOW,
                insufficient_information=True,
            )

        ci = self._compute_confidence_inputs(
            final_chunks=final_chunks,
            exact_article_matched=exact_article_matched,
            extracted_article=extracted_article,
            total_chunks_for_article=total_chunks_for_article,
            fallback_used=fallback_used,
        )

        partial_coverage_warning = ""
        if exact_article_matched and total_chunks_for_article > 0:
            retrieved_count = len([sc for sc in final_chunks if sc.chunk.article_number in extracted_article_numbers])
            if retrieved_count < total_chunks_for_article:
                partial_coverage_warning = (
                    f"تنبيه: تم استرداد {retrieved_count} من أصل {total_chunks_for_article} "
                    f"أجزاء المادة. قد لا تكون الإجابة شاملة لكامل المادة."
                )

        context = self._ctx_builder.build(final_chunks, is_article_query=is_article_query, article_number=extracted_article)

        # Build the prompt
        if is_article_query and exact_article_matched and query_meta.get("intent") == "article":
            prompt = ARTICLE_ANSWER_USER_PROMPT.format(
                article_number=extracted_article or (extracted_article_numbers[0] if extracted_article_numbers else ""),
                context=context,
                question=question,
            )
            system_prompt = ARTICLE_ANSWER_SYSTEM_PROMPT
        else:
            target_focus = query_meta.get("target_focus", "procedural_cases")
            enhanced_q = (
                f"{question}\n\n[تنبيه النظام: التركيز المطلوب هو '{target_focus}'. يجب الالتزام بالبنية المؤسسية "
                f"(الإجابة المباشرة، المواد، الاستثناءات، ما لم يرد باللائحة).]"
            )
            prompt = GROUNDED_ANSWER_USER_PROMPT.format(context=context, question=enhanced_q)
            system_prompt = GROUNDED_ANSWER_SYSTEM_PROMPT

        if conversation_context:
            prompt = f"{conversation_context}\n\n{prompt}"

        ctx = StreamingContext(
            prompt=prompt,
            system_prompt=system_prompt,
            final_chunks=final_chunks,
            query_meta=query_meta,
            ci=ci,
            extracted_article=extracted_article,
            extracted_article_numbers=extracted_article_numbers,
            is_article_query=is_article_query,
            exact_article_matched=exact_article_matched,
            partial_coverage_warning=partial_coverage_warning,
            t_start=t_start,
            retrieval_time=retrieval_time,
            dense_results=dense_results,
            sparse_results=sparse_results,
            fused_results_for_audit=fused_results_for_audit,
            total_chunks_for_article=total_chunks_for_article,
            context_chars=len(context),
        )
        return ctx, None

    async def validate_and_build_response(
        self, request: QueryRequest, full_answer: str, ctx: "StreamingContext | None" = None
    ) -> QueryResponse:
        """Run validation + build the final QueryResponse after streaming generation.

        Called by the streaming endpoint after all tokens have been received.
        If ctx is None, falls back to running the full pipeline (non-streaming mode).
        """
        if ctx is None:
            # Fallback: just return the streamed answer with minimal metadata
            return QueryResponse(
                answer=full_answer,
                citations=[],
                confidence=ConfidenceLevel.MEDIUM,
                insufficient_information=False,
            )

        if model_failed(full_answer):
            return model_failed_response(full_answer, ctx.final_chunks)

        answer = full_answer
        if ctx.partial_coverage_warning:
            answer = f"{answer}\n\n{ctx.partial_coverage_warning}"

        citations, confidence, insufficient, warning = self._validator.validate(
            answer, ctx.final_chunks, confidence_inputs=ctx.ci
        )
        rule_ok, rule_warning = self._validator.verify_rules(answer, ctx.final_chunks, query_meta=ctx.query_meta)
        if not rule_ok and not insufficient:
            if "Out of scope" in str(rule_warning):
                answer = FALLBACK_RESPONSE
                insufficient = True
                confidence = ConfidenceLevel.LOW
                warning = rule_warning

        used_chunks = [
            UsedChunk(
                chunk_id=sc.chunk.chunk_id,
                document_name=sc.chunk.document_name,
                page_number=sc.chunk.page_number,
                section_heading=sc.chunk.section_heading,
                relevance_score=round(sc.score, 4),
                text_preview=sc.chunk.text[:500],
            )
            for sc in ctx.final_chunks
        ]

        return QueryResponse(
            answer=answer,
            citations=citations,
            confidence=confidence,
            insufficient_information=insufficient,
            used_chunks=used_chunks,
            warning=warning,
        )
