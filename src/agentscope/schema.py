from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Category = Literal[
    "deploy_regression",
    "dependency_outage",
    "config_expiry",
    "resource_exhaustion",
    "data_pipeline_lag",
    "no_issue",
]
CATEGORIES: tuple[str, ...] = (
    "deploy_regression",
    "dependency_outage",
    "config_expiry",
    "resource_exhaustion",
    "data_pipeline_lag",
    "no_issue",
)


class Diagnosis(BaseModel):
    category: Category
    root_cause_service: str = Field(
        description="The service that is actually broken, not necessarily the one that alerted"
    )
    needs_rollback: bool
    evidence: list[str] = Field(
        description="Exact log lines or deploy facts that prove the diagnosis"
    )
    recommended_action: str
    summary: str
