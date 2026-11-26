"""Tools the investigation agent can call. Docstrings are the model-facing tool descriptions."""

from __future__ import annotations

import json
from functools import lru_cache

from langchain_core.tools import tool

from agentscope.data import load_dataset
from agentscope.retrieval import BM25Index


@lru_cache(maxsize=1)
def _index() -> BM25Index:
    return BM25Index(load_dataset().runbook_chunks)


@tool
def get_logs(service: str) -> str:
    """Get the recent log lines for one service.

    Args:
        service: The service name exactly as it appears in the alert, for example 'checkout'.
    """
    ds = load_dataset()
    lines = ds.logs.get(service)
    if lines is None:
        return f"unknown service: {service}. Known services: {', '.join(sorted(ds.logs))}"
    return "\n".join(lines)


@tool
def get_recent_deploys(service: str) -> str:
    """Get the recent deploys for one service, with version, previous version, time and change.

    Args:
        service: The service name exactly as it appears in the alert, for example 'checkout'.
    """
    ds = load_dataset()
    if service not in ds.deploys:
        return f"unknown service: {service}"
    deploys = ds.deploys[service]
    if not deploys:
        return f"no deploys recorded for {service} in the last 7 days"
    return json.dumps(deploys, indent=2)


@tool
def search_runbooks(query: str) -> str:
    """Search the on-call runbooks and incident policies. Returns the best matching excerpts.

    Args:
        query: What you are looking for, in plain words, for example 'connection pool exhausted'.
    """
    hits = _index().search(query, k=2)
    if not hits:
        return "no runbook matched that query"
    return "\n\n".join(f"[source: {chunk.source}]\n{chunk.text}" for chunk, _score in hits)


ALL_TOOLS = [get_logs, get_recent_deploys, search_runbooks]
