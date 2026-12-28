import secrets

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config.settings import get_settings

bearer_scheme = HTTPBearer(auto_error=False)


async def require_access_token(credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme)) -> bool:
    settings = get_settings()
    # In development mode with allow_unauthenticated_local, permit direct local access
    if settings.environment.lower() == "development" and settings.allow_unauthenticated_local:
        return True

    expected = settings.app_access_token.strip()
    if not expected:
        if settings.environment.lower() == "development" and settings.allow_unauthenticated_local:
            return True
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Set APP_ACCESS_TOKEN in backend/.env, or ALLOW_UNAUTHENTICATED_LOCAL=true for local use")
    supplied = credentials.credentials if credentials else ""
    if not supplied or not secrets.compare_digest(supplied, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required", headers={"WWW-Authenticate": "Bearer"})
    return True

