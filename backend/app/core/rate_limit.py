from collections import defaultdict, deque
from time import monotonic

from fastapi import HTTPException, Request, status

_buckets: dict[str, deque[float]] = defaultdict(deque)


def rate_limit(max_requests: int, window_seconds: int):
    async def dependency(request: Request) -> None:
        client = request.client.host if request.client else "unknown"
        now = monotonic()
        bucket = _buckets[client]
        while bucket and now - bucket[0] >= window_seconds:
            bucket.popleft()
        if len(bucket) >= max_requests:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Too many requests", headers={"Retry-After": str(window_seconds)})
        bucket.append(now)
    return dependency

