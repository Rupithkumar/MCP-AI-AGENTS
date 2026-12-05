"""Typed graph state definition (OpsState) and reducer semantics."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict, get_args, get_origin, get_type_hints


class OpsState(TypedDict, total=False):
    """Shared typed state passed across every node in the cited-agent-ops graph."""

    thread_id: str
    ticket_id: str
    ticket_text: str
    user_id: str
    vendor_id: str
    attachment_path: str
    attachment_text: str
    mutating_request: bool

    intent: str
    confidence: float
    route: str
    fallback_triggered: bool
    triage_reason: str
    triage_scores: dict[str, float]
    model_backend: str

    rag_answer: str
    rag_grounded: bool
    extracted_invoice: dict[str, Any] | None
    raw_tool_output: str
    pruned_chars: int
    original_tool_chars: int
    context_budget_chars: int
    memory_context: dict[str, Any]

    citations: Annotated[list[dict[str, Any]], operator.add]
    audit_log: Annotated[list[str], operator.add]
    node_timings: Annotated[list[dict[str, Any]], operator.add]

    critic_passed: bool
    critic_feedback: str
    validation_errors: list[str]
    retry_count: int
    max_retries: int

    requires_approval: bool
    proposed_action: dict[str, Any] | None
    approval_status: str
    approval_reviewer: str
    approval_reason: str

    escalated: bool
    escalation_reason: str
    final_response: str
    status: str


def _get_list_append_fields() -> set[str]:
    hints = get_type_hints(OpsState, include_extras=True)
    append_fields: set[str] = set()
    for field_name, hint in hints.items():
        if get_origin(hint) is Annotated:
            args = get_args(hint)
            if len(args) >= 2 and args[1] is operator.add:
                append_fields.add(field_name)
    return append_fields


APPEND_FIELDS = _get_list_append_fields()


def initial_state(
    thread_id: str,
    ticket_text: str,
    ticket_id: str = "TKT-001",
    user_id: str = "",
    vendor_id: str = "",
    attachment_path: str = "",
    attachment_text: str = "",
    mutating_request: bool = False,
    max_retries: int = 2,
    context_budget_chars: int = 1500,
) -> OpsState:
    """Create a clean initial OpsState with safe defaults."""
    return OpsState(
        thread_id=thread_id,
        ticket_id=ticket_id,
        ticket_text=ticket_text,
        user_id=user_id,
        vendor_id=vendor_id,
        attachment_path=attachment_path,
        attachment_text=attachment_text,
        mutating_request=mutating_request,
        intent="",
        confidence=0.0,
        route="",
        fallback_triggered=False,
        triage_reason="",
        triage_scores={},
        model_backend="",
        rag_answer="",
        rag_grounded=False,
        extracted_invoice=None,
        raw_tool_output="",
        pruned_chars=0,
        original_tool_chars=0,
        context_budget_chars=context_budget_chars,
        memory_context={},
        citations=[],
        audit_log=[],
        node_timings=[],
        critic_passed=False,
        critic_feedback="",
        validation_errors=[],
        retry_count=0,
        max_retries=max_retries,
        requires_approval=False,
        proposed_action=None,
        approval_status="not_required",
        approval_reviewer="",
        approval_reason="",
        escalated=False,
        escalation_reason="",
        final_response="",
        status="running",
    )


def apply_state_update(current: OpsState, update: dict[str, Any]) -> OpsState:
    """Merge a partial node update into OpsState using declared Annotated reducers."""
    merged: dict[str, Any] = dict(current)
    for key, value in update.items():
        if key in APPEND_FIELDS:
            existing = list(merged.get(key) or [])
            addition = list(value or [])
            merged[key] = existing + addition
        else:
            merged[key] = value
    return OpsState(**merged)  # type: ignore[typeddict-item]
