"""The work a thread is doing (work plan C12): document, stage and work item, read by the trace so that every agent
run and model call is attributed to them, whatever thread or pool runs it.

    with doing(doc_id="D1", stage="EXTRACT", work_item_id=42):
        ...                                   # model calls made here carry doc_id, stage, work_item_id

Thread pools do not inherit context variables: submit with `in_context(fn)` to carry the current one over.
"""
from __future__ import annotations

import contextlib
import contextvars
from typing import Callable

_current: contextvars.ContextVar[dict] = contextvars.ContextVar("agentee_work", default={})


def current() -> dict:
    """{"doc_id", "stage", "work_item_id"} of the running work, or {} outside any."""
    return _current.get()


@contextlib.contextmanager
def doing(doc_id: str | None, stage: str | None, work_item_id: int | None = None):
    token = _current.set({"doc_id": doc_id, "stage": stage, "work_item_id": work_item_id})
    try:
        yield
    finally:
        _current.reset(token)


def in_context(fn: Callable) -> Callable:
    """`fn` wrapped to run in a copy of the caller's context (for ThreadPoolExecutor.map / submit)."""
    work = current()

    def run(*args, **kwargs):
        with doing(work.get("doc_id"), work.get("stage"), work.get("work_item_id")):
            return fn(*args, **kwargs)
    return run
