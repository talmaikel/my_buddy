"""Optional Respan tracing of agent runs. Without RESPAN_API_KEY every function here is a no-op.

Model calls still go straight to OpenRouter; Respan only receives the spans we create. The SDK's
decorators record a function's arguments and return value, so we decorate a function that takes
no arguments and returns only what we chose to record, with API keys removed.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, TypeVar

from opentelemetry.trace import StatusCode
from respan_tracing import RespanTelemetry, get_client, task, tool, workflow

from my_buddy import NAME

__all__ = ["init", "flush", "traced", "set_attributes", "set_error", "task", "tool", "workflow"]

T = TypeVar("T")

KEY_VARIABLES = ("OPENROUTER_API_KEY", "RESPAN_API_KEY")
# Keys that are not ours but may sit in a project file the model reads.
_KEY_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")
REDACTED = "[redacted]"

_enabled = False


def init() -> bool:
    """Start Respan tracing once, if RESPAN_API_KEY is set. Returns whether tracing is on."""
    global _enabled
    api_key = os.getenv("RESPAN_API_KEY")
    if _enabled or not api_key:
        return _enabled
    # No auto-instrumentation: it could record HTTP requests, and the spans we want are explicit.
    RespanTelemetry(app_name=NAME, api_key=api_key, log_level="WARNING", is_auto_instrument=False)
    _enabled = True
    return True


def flush() -> None:
    """Send any spans still waiting. Call before the program exits."""
    if _enabled:
        get_client().flush()


def redact(value: Any) -> Any:
    """A copy of value (str, dict, list) with API keys replaced."""
    if isinstance(value, dict):
        return {key: redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item) for item in value]
    if not isinstance(value, str):
        return value
    for name in KEY_VARIABLES:
        secret = os.getenv(name)
        if secret:
            value = value.replace(secret, REDACTED)
    return _KEY_PATTERN.sub(REDACTED, value)


def traced(
    decorator: Callable, name: str, run: Callable[[], T], span_input: Any, output: Callable[[T], Any]
) -> T:
    """Call run() inside a span made by `decorator` (workflow, task or tool) and return its result.

    `span_input` is recorded as the span's input, and `output(result)` as its output.
    """
    if not _enabled:
        return run()
    box: list[T] = []

    def body():
        set_attributes({"traceloop.entity.input": json.dumps(redact(span_input))})
        box.append(run())
        return redact(output(box[0]))

    decorator(name=name)(body)()
    return box[0]


def set_attributes(attributes: dict[str, Any]) -> None:
    """Add attributes to the current span. None values are left out."""
    if _enabled:
        get_client().update_current_span(
            attributes={k: redact(v) for k, v in attributes.items() if v is not None}
        )


def set_error(message: str) -> None:
    """Mark the current span as failed."""
    if _enabled:
        get_client().update_current_span(status=StatusCode.ERROR, status_description=redact(message))
