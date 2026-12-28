from fastapi import APIRouter, Depends

from app.api.documents import router as documents_router
from app.api.query import router as query_router
from app.api.stream import router as stream_router
from app.api.speech import router as speech_router
from app.api.health import router as health_router
from app.api.settings import router as settings_router
from app.core.security import require_access_token

api_router = APIRouter()
protected = [Depends(require_access_token)]

api_router.include_router(health_router)
api_router.include_router(documents_router, dependencies=protected)
api_router.include_router(query_router, dependencies=protected)
api_router.include_router(stream_router, dependencies=protected)
api_router.include_router(speech_router, dependencies=protected)
api_router.include_router(settings_router, dependencies=protected)

