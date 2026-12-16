"""Server-Sent Events formatting for graph progress streams."""
from __future__ import annotations

import json
from typing import Iterable, Iterator

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}


def format_sse(event: dict) -> str:
    """Format one event as an SSE ``data:`` frame."""
    payload = json.dumps(event, ensure_ascii=False, default=str)
    return f"data: {payload}\n\n"


def sse_chunks(events: Iterable[dict]) -> Iterator[str]:
    """Yield one formatted SSE frame per event."""
    for event in events:
        yield format_sse(event)


# Backwards-friendly alias used by callers that name the generator after the stream.
sse_stream = sse_chunks
