"""Pure-ASGI guard for POST /research: authenticate and cap the request size
BEFORE the multipart body is parsed, so unauthenticated or oversized uploads are cut off early."""
from fastapi import HTTPException
from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from app.api.security import resolve_user
from app.config import settings


def max_request_bytes() -> int:
    return (settings.max_upload_files * settings.max_upload_mb + 1) * 1024 * 1024


class RequestGuardMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/research":
            return await self.app(scope, receive, send)

        headers = Headers(scope=scope)
        if resolve_user(headers.get("x-api-key")) is None:
            resp = JSONResponse({"detail": "Missing or invalid API key"}, 401,
                                headers={"WWW-Authenticate": "ApiKey"})
            return await resp(scope, receive, send)

        limit = max_request_bytes()
        length = headers.get("content-length")
        if length and length.isdigit() and int(length) > limit:
            resp = JSONResponse({"detail": f"Request too large (max {limit // 1024 // 1024} MB)"}, 413)
            return await resp(scope, receive, send)

        total = 0

        async def limited_receive():  # also covers chunked uploads with no Content-Length
            nonlocal total
            message = await receive()
            if message["type"] == "http.request":
                total += len(message.get("body", b""))
                if total > limit:
                    raise HTTPException(413, f"Request too large (max {limit // 1024 // 1024} MB)")
            return message

        await self.app(scope, limited_receive, send)
