"""
Query API endpoint for the RAG pipeline.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, Request

from app.schemas.query import QueryRequest, QueryResponse
from app.core.rate_limit import rate_limit

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/query", tags=["query"], dependencies=[Depends(rate_limit(30, 60))])


@router.post("", response_model=QueryResponse)
async def submit_query(request: Request, query_request: QueryRequest):
    """Submit a question and receive a grounded answer with citations."""
    container = request.app.state.container

    try:
        query_engine = container.get_query_engine()
        response = await query_engine.query(query_request)
        return response
    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except TimeoutError as e:
        raise HTTPException(status_code=504, detail=str(e))
    except Exception as e:
        logger.error(f"Query failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")
