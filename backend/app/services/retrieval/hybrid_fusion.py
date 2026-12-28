"""
Hybrid retrieval fusion using Reciprocal Rank Fusion (RRF).

Combines ranked results from dense and sparse retrieval into a single
merged ranking. RRF is preferred because it works without requiring
scores from different systems to be on the same scale.
"""

import logging
from collections import defaultdict

from app.core.interfaces import ScoredChunk

logger = logging.getLogger(__name__)


class HybridFusion:
    """Reciprocal Rank Fusion (RRF) for merging dense + sparse retrieval results."""

    def __init__(self, k: int = 60):
        """
        Args:
            k: RRF constant. Standard value is 60. Higher values reduce the
               impact of high rankings from a single source.
        """
        self.k = k

    def fuse(
        self,
        dense_results: list[ScoredChunk],
        sparse_results: list[ScoredChunk],
    ) -> list[ScoredChunk]:
        """Fuse dense and sparse results using RRF.

        Formula: RRF_score(d) = Σ 1 / (k + rank_i(d))
        where rank_i is the rank of document d in result list i (1-indexed).
        """
        # Build RRF score map
        rrf_scores: dict[str, float] = defaultdict(float)
        chunk_map: dict[str, ScoredChunk] = {}

        # Process dense results
        for rank, scored_chunk in enumerate(dense_results, start=1):
            cid = scored_chunk.chunk.chunk_id
            rrf_scores[cid] += 1.0 / (self.k + rank)
            chunk_map[cid] = scored_chunk

        # Process sparse results
        for rank, scored_chunk in enumerate(sparse_results, start=1):
            cid = scored_chunk.chunk.chunk_id
            rrf_scores[cid] += 1.0 / (self.k + rank)
            if cid not in chunk_map:
                chunk_map[cid] = scored_chunk

        # Sort by fused RRF score descending
        sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)

        fused_results: list[ScoredChunk] = []
        for cid in sorted_ids:
            original = chunk_map[cid]
            fused = ScoredChunk(
                chunk=original.chunk,
                score=rrf_scores[cid],
                source="fused",
            )
            fused_results.append(fused)

        logger.debug(
            f"RRF fusion: {len(dense_results)} dense + {len(sparse_results)} sparse "
            f"→ {len(fused_results)} fused results"
        )

        return fused_results
