"""
Streaming Query API endpoint — Server-Sent Events (SSE).

Strategy:
- Phase A: Run retrieval + context building via query_engine.prepare_for_streaming()
- Phase B: Stream LLM tokens token-by-token
- Phase C: Run validation and return full QueryResponse in the 'done' event

SSE event format:
    data: {"type": "token",   "content": "..."}   — one chunk per word/phrase
    data: {"type": "done",    "response": {...}}   — full QueryResponse metadata
    data: {"type": "error",   "message": "..."}    — on failure
"""

import asyncio
import json
import logging

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.schemas.query import QueryRequest
from app.core.rate_limit import rate_limit
from app.services.generation.api_generator import APILLMGenerator

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/query", tags=["query"], dependencies=[Depends(rate_limit(20, 60))])


def _sse(data: dict) -> str:
    """Format a dict as a single SSE data line."""
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


# Tell-tale openings of leaked reasoning / chain-of-thought from reasoning models.
# When detected at the very start of a streamed answer, the whole stream is
# treated as internal commentary and suppressed (the 'done' event still carries
# the full text for validation; the UI replaces it with the final answer).
_COT_STARTERS = (
    "we need", "let me", "i'll", "i will", "first,", "okay", "alright",
    "hmm", "the user", "my task", "looking at", "as per the rules",
    "according to the context", "to answer", "must follow",
)

# Characters stripped before matching: markdown wrappers and whitespace.
# Built from chr() codes so the definition contains no escape sequences.
STRIP_CHARS = "*#>- " + chr(34) + chr(39) + chr(10) + chr(13)


def _looks_like_leaked_cot(answer_so_far: str) -> bool:
    """Heuristic: detect English meta-commentary leaking into an Arabic-answer stream.

    Called on the STARTUP BUFFER only (first ~60 chars). Strips common markdown
    wrappers (**bold**, ###, quotes) before matching, so a leak that begins with
    formatting characters is still caught.
    """
    head = answer_so_far.strip().lower()
    if not head:
        return False
    # Arabic anywhere near the start → real answer, never suppress
    if any("\u0600" <= c <= "\u06ff" for c in head[:120]):
        return False
    stripped = head.lstrip(STRIP_CHARS)
    return stripped.startswith(_COT_STARTERS)


@router.post("/stream")
async def stream_query(request: Request, query_request: QueryRequest):
    """Submit a question and receive a streaming SSE response.

    Architecture:
    - Phase A (fast, ~1-2s): Retrieval, reranking, context building
    - Phase B (streaming): LLM generation token-by-token
    - Phase C (fast): Validation, citation extraction, final response
    """
    container = request.app.state.container

    async def event_generator():
        try:
            query_engine = container.get_query_engine()
            llm = container.get_llm_provider()

            # ── Phase A: Retrieval + Context ─────────────────────────────────
            ctx, early_response = await query_engine.prepare_for_streaming(query_request)

            # Pipeline short-circuited (out-of-scope, no chunks, etc.)
            if early_response is not None:
                # Simulate streaming for consistent UX
                words = early_response.answer.split(" ")
                for i, word in enumerate(words):
                    chunk = word if i == 0 else f" {word}"
                    yield _sse({"type": "token", "content": chunk})
                    await asyncio.sleep(0)
                yield _sse({"type": "done", "response": early_response.model_dump()})
                return

            # ── Phase B: LLM Generation (streaming) ──────────────────────────
            full_answer = ""

            if isinstance(llm, APILLMGenerator):
                # Real streaming with a STARTUP BUFFER.
                #
                # Why buffering is required: free reasoning models intermittently
                # leak their internal English chain-of-thought ("We need to
                # answer..."). Tokens arrive as tiny fragments, so a per-chunk
                # check can never catch the leak before the first words reach
                # the user. We therefore hold the opening of the answer until it
                # is provably Arabic (or long enough to be committed), then
                # stream the rest directly. The user never sees leaked CoT.
                buffer = ""
                leaked_cot = False
                COMMIT_AFTER = 60   # commit buffer once this many chars are healthy

                async for chunk in llm.generate_stream(ctx.prompt, system_prompt=ctx.system_prompt):
                    full_answer += chunk
                    if leaked_cot:
                        continue  # silently accumulate; will regenerate below
                    if buffer is not None:
                        buffer += chunk
                        if _looks_like_leaked_cot(buffer):
                            leaked_cot = True
                            continue
                        # Commit once we have enough healthy text to be sure,
                        # or as soon as any Arabic letter appears.
                        has_arabic = any("\u0600" <= c <= "\u06FF" for c in buffer)
                        if has_arabic or len(buffer) >= COMMIT_AFTER:
                            yield _sse({"type": "token", "content": buffer})
                            buffer = None  # None = committed, stream directly now
                        continue
                    yield _sse({"type": "token", "content": chunk})

                if leaked_cot:
                    # Streamed output was internal commentary, not an answer.
                    # Regenerate cleanly via the blocking path (which enables
                    # the reasoning field) and simulate-stream the result.
                    logger.warning("Leaked chain-of-thought detected in stream; regenerating cleanly.")
                    full_answer = await llm.generate(ctx.prompt, system_prompt=ctx.system_prompt)
                    words = full_answer.split(" ")
                    for i, word in enumerate(words):
                        chunk = word if i == 0 else f" {word}"
                        yield _sse({"type": "token", "content": chunk})
                        await asyncio.sleep(0)
                elif buffer:
                    # Stream ended while still inside the startup buffer
                    # (very short answers): flush whatever healthy text remains.
                    if not _looks_like_leaked_cot(buffer):
                        yield _sse({"type": "token", "content": buffer})
            else:
                # Fallback: blocking generate, then simulate word-by-word streaming
                full_answer = await llm.generate(ctx.prompt, system_prompt=ctx.system_prompt)
                words = full_answer.split(" ")
                for i, word in enumerate(words):
                    chunk = word if i == 0 else f" {word}"
                    yield _sse({"type": "token", "content": chunk})
                    await asyncio.sleep(0.015)  # ~15ms per word for natural feel

            # ── Phase C: Validation + Final Response ─────────────────────────
            final_response = await query_engine.validate_and_build_response(
                query_request, full_answer, ctx=ctx
            )
            yield _sse({"type": "done", "response": final_response.model_dump()})

        except Exception as e:
            logger.error(f"Streaming query failed: {e}", exc_info=True)
            yield _sse({"type": "error", "message": str(e)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # Prevent Nginx from buffering SSE
        },
    )
