"""Shared dependencies for the MMS app (REST + Chainlit).

No auth (Q8 ruling): one module-level service, plain thread_id sessions.
"""
from __future__ import annotations

from domain.mms.bundle import bundle

SVC = bundle.service_factory()


def get_service():
    return SVC
