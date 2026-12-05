"""Pydantic schemas for citations, invoices, triage decisions, verification, and HITL approvals."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Citation(BaseModel):
    """Structured source-grounded citation returned by RAG or document MCP tools."""

    doc_id: str = Field(..., min_length=1, description="Stable document identifier, e.g. POL-REFUND-01")
    title: str = Field(..., min_length=1)
    section: str = Field(default="general")
    snippet: str = Field(..., min_length=1)
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    source_uri: str = Field(default="")


class LineItem(BaseModel):
    """Single invoice line item."""

    description: str = Field(..., min_length=1)
    quantity: float = Field(..., gt=0)
    unit_price: float = Field(..., ge=0)
    amount: float = Field(..., ge=0)


class InvoiceExtraction(BaseModel):
    """Typed invoice extraction payload emitted by doc_server."""

    invoice_number: str = Field(..., min_length=1)
    vendor: str = Field(..., min_length=1)
    invoice_date: str = Field(default="")
    due_date: str = Field(default="")
    currency: str = Field(default="USD", min_length=3, max_length=3)
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: float = Field(..., ge=0)
    tax_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    tax: float = Field(..., ge=0)
    total: float = Field(..., ge=0)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    source_file: str = Field(default="inline_attachment")
    recalculated: bool = Field(default=False)

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, v: str) -> str:
        return v.strip().upper()


class TriageDecision(BaseModel):
    """Output of the ticket classifier and deterministic routing guardrails."""

    intent: Literal["billing", "policy", "escalation", "general"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    route: Literal["invoice_extract", "cited_rag", "escalate"]
    fallback_triggered: bool = False
    reason: str = ""
    model_backend: str = "local_calibrated"
    scores: dict[str, float] = Field(default_factory=dict)
    latency_ms: float = 0.0


class VerificationResult(BaseModel):
    """Structured Critic/Verifier assessment of extraction, math, and citation grounding."""

    passed: bool
    schema_valid: bool = True
    math_valid: bool = True
    citations_valid: bool = True
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    feedback: str = ""


class ProposedAction(BaseModel):
    """Mutating or customer-facing action queued for Human-in-the-Loop (HITL) approval."""

    action_type: Literal[
        "approve_invoice_payment",
        "issue_refund",
        "dispatch_external_reply",
        "escalate_to_human",
        "read_only_summary",
    ]
    summary: str
    mutating: bool = False
    amount: float | None = None
    currency: str | None = None
    risk_level: Literal["low", "medium", "high"] = "low"
    target_ref: str = ""


class ApprovalDecision(BaseModel):
    """Explicit human sign-off payload used to resume a paused HITL checkpoint."""

    approved: bool
    reviewer: str = Field(default="ops-reviewer", min_length=1)
    reason: str = Field(default="")
    decided_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class NodeTiming(BaseModel):
    """Observability timing span for a single graph node execution."""

    node: str
    duration_ms: float
    attempt: int = 1
    status: str = "ok"
