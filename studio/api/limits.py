"""Bound JSON intake before parsing potentially large uploaded datasets."""

from starlette.responses import JSONResponse


class IntakeBodyLimit:
    def __init__(self, app, max_bytes=32 * 1024 * 1024):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope.get("method") not in {"POST", "PUT"}
                or not scope.get("path", "").startswith(("/api/datasets/", "/api/experiments/", "/api/benchmark/", "/api/generation/"))):
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        length = headers.get(b"content-length")
        if length is not None:
            try:
                too_large = int(length) > self.max_bytes or int(length) < 0
            except ValueError:
                return await JSONResponse({"detail": "Invalid request body length."}, status_code=400)(scope, receive, send)
            if too_large:
                return await JSONResponse({"detail": "The intake request exceeds the 32 MiB limit."}, status_code=413)(scope, receive, send)
        messages, total = [], 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            total += len(message.get("body", b""))
            if total > self.max_bytes:
                return await JSONResponse({"detail": "The intake request exceeds the 32 MiB limit."}, status_code=413)(scope, receive, send)
            messages.append(message)
            if not message.get("more_body", False):
                break
        iterator = iter(messages)

        async def bounded_receive():
            try:
                return next(iterator)
            except StopIteration:
                return await receive()

        return await self.app(scope, bounded_receive, send)
