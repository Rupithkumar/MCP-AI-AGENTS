"""Stateful workflow nodes: Triage, Invoice MCP, Cited RAG MCP, Critic, Approval Gate, and Finalize."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import Settings
from src.graph.state import OpsState
from src.mcp_servers.auth import MCPToolRegistry
from src.memory import ScopedMemoryStore, prune_tool_output
from src.models.classifier import TicketClassifier
from src.models.schemas import InvoiceExtraction, NodeTiming, ProposedAction, VerificationResult


def _timing(node: str, start: float, attempt: int = 1, status: str = "ok") -> dict[str, Any]:
    elapsed = round((time.perf_counter() - start) * 1000.0, 3)
    return NodeTiming(node=node, duration_ms=elapsed, attempt=attempt, status=status).model_dump()


class OpsNodes:
    """Container binding configured classifier, MCP tool registries, and memory store to graph nodes."""

    def __init__(
        self,
        settings: Settings,
        classifier: TicketClassifier,
        rag_registry: MCPToolRegistry,
        doc_registry: MCPToolRegistry,
        memory_store: ScopedMemoryStore | None = None,
    ) -> None:
        self.settings = settings
        self.classifier = classifier
        self.rag_registry = rag_registry
        self.doc_registry = doc_registry
        self.memory_store = memory_store

    def triage_node(self, state: OpsState) -> dict[str, Any]:
        start = time.perf_counter()
        has_attachment = bool(state.get("attachment_path") or state.get("attachment_text"))
        decision = self.classifier.classify(
            ticket_text=state.get("ticket_text", ""),
            has_attachment=has_attachment,
        )

        memory_ctx: dict[str, Any] = {}
        if self.memory_store is not None:
            memory_ctx = self.memory_store.load_context(
                user_id=state.get("user_id") or None,
                vendor_id=state.get("vendor_id") or None,
            )

        escalated = decision.route == "escalate"
        escalation_reason = decision.reason if escalated else ""

        audit_entry = (
            f"[triage] intent={decision.intent} confidence={decision.confidence:.2f} "
            f"route={decision.route} fallback={decision.fallback_triggered} ({decision.reason})"
        )
        return {
            "intent": decision.intent,
            "confidence": decision.confidence,
            "route": decision.route,
            "fallback_triggered": decision.fallback_triggered,
            "triage_reason": decision.reason,
            "triage_scores": decision.scores,
            "model_backend": decision.model_backend,
            "memory_context": memory_ctx,
            "escalated": escalated,
            "escalation_reason": escalation_reason,
            "audit_log": [audit_entry],
            "node_timings": [_timing("triage", start)],
        }

    def invoice_extract_node(self, state: OpsState) -> dict[str, Any]:
        start = time.perf_counter()
        attempt = int(state.get("retry_count", 0))
        result = self.doc_registry.call_tool(
            "extract_invoice",
            {
                "document_text": state.get("attachment_text", ""),
                "file_path": state.get("attachment_path", ""),
                "critic_feedback": state.get("critic_feedback", ""),
                "retry_attempt": attempt,
            },
        )

        budget = int(state.get("context_budget_chars") or self.settings.context_prune_max_chars)
        raw_payload = json.dumps(result, ensure_ascii=False)
        prune_res = prune_tool_output(raw_payload, max_chars=budget)

        invoice = result.get("invoice")
        citations = result.get("citations") or []
        audit_entry = (
            f"[invoice_extract] attempt={attempt + 1} ok={result.get('ok')} "
            f"vendor={invoice.get('vendor') if isinstance(invoice, dict) else 'None'} "
            f"recalculated={invoice.get('recalculated') if isinstance(invoice, dict) else False} "
            f"pruned={prune_res.chars_saved}chars"
        )
        return {
            "extracted_invoice": invoice,
            "raw_tool_output": prune_res.text,
            "original_tool_chars": prune_res.original_chars,
            "pruned_chars": prune_res.chars_saved,
            "citations": citations,
            "audit_log": [audit_entry],
            "node_timings": [_timing("invoice_extract", start, attempt=attempt + 1)],
        }

    def cited_rag_node(self, state: OpsState) -> dict[str, Any]:
        start = time.perf_counter()
        attempt = int(state.get("retry_count", 0))
        top_k = 3 if attempt == 0 else 5
        min_score = 0.12 if attempt == 0 else 0.08

        result = self.rag_registry.call_tool(
            "search_policy_docs",
            {
                "query": state.get("ticket_text", ""),
                "top_k": top_k,
                "min_score": min_score,
            },
        )

        budget = int(state.get("context_budget_chars") or self.settings.context_prune_max_chars)
        raw_answer = str(result.get("answer", ""))
        prune_res = prune_tool_output(raw_answer, max_chars=budget)
        citations = result.get("citations") or []

        audit_entry = (
            f"[cited_rag] attempt={attempt + 1} grounded={result.get('grounded')} "
            f"citations={len(citations)} pruned={prune_res.chars_saved}chars"
        )
        return {
            "rag_answer": prune_res.text,
            "rag_grounded": bool(result.get("grounded")),
            "raw_tool_output": prune_res.text,
            "original_tool_chars": prune_res.original_chars,
            "pruned_chars": prune_res.chars_saved,
            "citations": citations,
            "audit_log": [audit_entry],
            "node_timings": [_timing("cited_rag", start, attempt=attempt + 1)],
        }

    def critic_node(self, state: OpsState) -> dict[str, Any]:
        start = time.perf_counter()
        route = state.get("route", "")
        retry_count = int(state.get("retry_count", 0))
        max_retries = int(state.get("max_retries", self.settings.max_retries))
        citations = state.get("citations") or []

        errors: list[str] = []
        warnings: list[str] = []
        schema_valid = True
        math_valid = True
        citations_valid = True

        if route == "invoice_extract":
            inv_raw = state.get("extracted_invoice")
            if not isinstance(inv_raw, dict):
                schema_valid = False
                errors.append("Missing extracted invoice payload.")
            else:
                try:
                    inv = InvoiceExtraction(**inv_raw)
                except Exception as exc:
                    schema_valid = False
                    if hasattr(exc, "errors"):
                        details = ", ".join(
                            f"{'.'.join(str(p) for p in err.get('loc', ()))}: {err.get('msg', '')}"
                            for err in exc.errors()
                        )
                        errors.append(f"Invoice schema validation failed ({details})")
                    else:
                        errors.append(f"Invoice schema validation failed: {exc}")
                    inv = None

                if inv is not None:
                    if not inv.line_items:
                        schema_valid = False
                        errors.append("Invoice must include at least one line item.")
                    else:
                        for idx, item in enumerate(inv.line_items, start=1):
                            expected_amt = round(item.quantity * item.unit_price, 2)
                            if abs(expected_amt - item.amount) > 0.02:
                                math_valid = False
                                errors.append(
                                    f"Line item {idx} math mismatch: {item.quantity} * {item.unit_price} "
                                    f"= {expected_amt}, extracted {item.amount}."
                                )

                        sum_items = round(sum(i.amount for i in inv.line_items), 2)
                        if abs(sum_items - inv.subtotal) > 0.02:
                            math_valid = False
                            errors.append(
                                f"Subtotal arithmetic mismatch: sum(line_items)={sum_items:.2f}, "
                                f"extracted subtotal={inv.subtotal:.2f}."
                            )

                    expected_total = round(inv.subtotal + inv.tax, 2)
                    if abs(expected_total - inv.total) > 0.02:
                        math_valid = False
                        errors.append(
                            f"Total arithmetic mismatch: subtotal({inv.subtotal:.2f}) + tax({inv.tax:.2f}) "
                            f"= {expected_total:.2f}, extracted total={inv.total:.2f}."
                        )

            if not citations:
                citations_valid = False
                errors.append("Missing source citation for extracted invoice.")

        elif route == "cited_rag":
            rag_answer = str(state.get("rag_answer", "")).strip()
            if not citations or not state.get("rag_grounded"):
                citations_valid = False
                errors.append("No grounded policy citations found for ticket query.")
            else:
                doc_ids = [str(c.get("doc_id", "")) for c in citations if c.get("doc_id")]
                if not any(f"[{doc_id}" in rag_answer for doc_id in doc_ids):
                    citations_valid = False
                    errors.append("RAG answer is missing inline [DOC_ID] citation markers.")

        passed = schema_valid and math_valid and citations_valid and not errors
        feedback = "; ".join(errors) if errors else "All schema, arithmetic, and citation checks passed."

        verification = VerificationResult(
            passed=passed,
            schema_valid=schema_valid,
            math_valid=math_valid,
            citations_valid=citations_valid,
            errors=errors,
            warnings=warnings,
            feedback=feedback,
        )

        escalated = bool(state.get("escalated", False))
        escalation_reason = str(state.get("escalation_reason", ""))

        if passed:
            new_retry_count = retry_count
        elif retry_count < max_retries:
            new_retry_count = retry_count + 1
        else:
            new_retry_count = retry_count
            escalated = True
            escalation_reason = (
                f"Critic validation failed after {max_retries} bounded retries: {verification.feedback}"
            )

        audit_entry = (
            f"[critic] passed={passed} schema={schema_valid} math={math_valid} "
            f"citations={citations_valid} retries={new_retry_count}/{max_retries} "
            f"escalated={escalated}"
        )
        return {
            "critic_passed": passed,
            "critic_feedback": verification.feedback,
            "validation_errors": verification.errors,
            "retry_count": new_retry_count,
            "escalated": escalated,
            "escalation_reason": escalation_reason,
            "audit_log": [audit_entry],
            "node_timings": [_timing("critic", start, attempt=retry_count + 1, status="pass" if passed else "fail")],
        }

    def approval_gate_node(self, state: OpsState) -> dict[str, Any]:
        start = time.perf_counter()

        if state.get("escalated"):
            action = ProposedAction(
                action_type="escalate_to_human",
                summary=state.get("escalation_reason") or "Escalated for human triage.",
                mutating=False,
                risk_level="high",
                target_ref=state.get("ticket_id", ""),
            )
            return {
                "requires_approval": False,
                "proposed_action": action.model_dump(),
                "approval_status": "not_required",
                "audit_log": ["[approval_gate] bypassed (ticket escalated to human queue)"],
                "node_timings": [_timing("approval_gate", start)],
            }

        route = state.get("route", "")
        ticket_lower = state.get("ticket_text", "").lower()
        mutating_flag = bool(state.get("mutating_request", False))
        vendor_prefs = (state.get("memory_context") or {}).get("vendor", {})
        threshold = float(vendor_prefs.get("approval_threshold", self.settings.approval_amount_threshold))

        requires_approval = False
        action: ProposedAction

        if route == "invoice_extract":
            inv = state.get("extracted_invoice") or {}
            total = float(inv.get("total") or 0.0)
            currency = str(inv.get("currency") or "USD")
            inv_no = str(inv.get("invoice_number") or "UNKNOWN")
            vendor = str(inv.get("vendor") or "Unknown Vendor")

            is_refund = "refund" in ticket_lower or "credit" in ticket_lower
            is_payout = any(kw in ticket_lower for kw in ("approve", "pay", "process", "release", "remit")) or mutating_flag
            requires_approval = is_refund or is_payout or total >= threshold

            action = ProposedAction(
                action_type="issue_refund" if is_refund else "approve_invoice_payment",
                summary=f"{'Issue refund' if is_refund else 'Approve payment'} for {inv_no} ({vendor}) totaling {currency} {total:.2f}",
                mutating=requires_approval,
                amount=total,
                currency=currency,
                risk_level="high" if total >= 1000.0 or is_refund else "medium",
                target_ref=inv_no,
            )
        else:
            external_mutating = mutating_flag or any(
                kw in ticket_lower for kw in ("send reply", "issue refund", "process refund", "approve exception")
            )
            requires_approval = external_mutating
            action = ProposedAction(
                action_type="dispatch_external_reply" if external_mutating else "read_only_summary",
                summary=(
                    "Dispatch customer-facing resolution with policy commitment"
                    if external_mutating
                    else "Return read-only cited policy guidance"
                ),
                mutating=external_mutating,
                risk_level="medium" if external_mutating else "low",
                target_ref=state.get("ticket_id", ""),
            )

        current_status = state.get("approval_status", "not_required")
        if requires_approval and current_status not in ("approved", "rejected"):
            return {
                "requires_approval": True,
                "proposed_action": action.model_dump(),
                "approval_status": "pending",
                "status": "awaiting_approval",
                "audit_log": [
                    f"[approval_gate] HITL PAUSE triggered for {action.action_type} ({action.summary})"
                ],
                "node_timings": [_timing("approval_gate", start, status="paused")],
            }

        audit_msg = (
            f"[approval_gate] decision={current_status} reviewer={state.get('approval_reviewer', 'n/a')}"
            if requires_approval
            else f"[approval_gate] read-only action ({action.action_type}); no HITL pause required"
        )
        return {
            "requires_approval": requires_approval,
            "proposed_action": action.model_dump(),
            "approval_status": current_status if requires_approval else "not_required",
            "audit_log": [audit_msg],
            "node_timings": [_timing("approval_gate", start)],
        }

    def finalize_node(self, state: OpsState) -> dict[str, Any]:
        start = time.perf_counter()
        escalated = bool(state.get("escalated", False))
        approval_status = state.get("approval_status", "not_required")
        route = state.get("route", "")
        citations = state.get("citations") or []
        cite_ids = sorted({str(c.get("doc_id")) for c in citations if c.get("doc_id")})

        if escalated:
            status = "escalated"
            final_response = (
                f"ESCALATED [{state.get('ticket_id')}]: {state.get('escalation_reason')}. "
                "Ticket routed to operations queue with full audit trail."
            )
        elif approval_status == "rejected":
            status = "completed_rejected"
            final_response = (
                f"ACTION REJECTED by {state.get('approval_reviewer', 'reviewer')}: "
                f"{state.get('approval_reason') or 'No reason provided'}. "
                "No external or financial mutation was executed."
            )
        elif approval_status == "approved":
            status = "completed_approved"
            proposed = state.get("proposed_action") or {}
            final_response = (
                f"APPROVED & EXECUTED by {state.get('approval_reviewer', 'reviewer')}: "
                f"{proposed.get('summary', 'Action completed')}. "
                f"Sources: {', '.join(cite_ids) if cite_ids else 'N/A'}."
            )
        else:
            status = "completed"
            if route == "invoice_extract":
                inv = state.get("extracted_invoice") or {}
                final_response = (
                    f"Invoice {inv.get('invoice_number')} from {inv.get('vendor')} validated "
                    f"(Total: {inv.get('currency')} {inv.get('total')}). Sources: {', '.join(cite_ids)}."
                )
            else:
                final_response = (
                    f"{state.get('rag_answer', '')}\n"
                    f"Verified Citations: {', '.join(cite_ids)}."
                ).strip()

        audit_entry = f"[finalize] status={status} citations={len(cite_ids)}"
        timing = _timing("finalize", start)
        self._emit_trace(state, status=status, final_response=final_response)

        return {
            "status": status,
            "final_response": final_response,
            "audit_log": [audit_entry],
            "node_timings": [timing],
        }

    def _emit_trace(self, state: OpsState, status: str, final_response: str) -> None:
        trace_path = self.settings.trace_log_path
        if not trace_path or trace_path == "none":
            return
        try:
            p = Path(trace_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "thread_id": state.get("thread_id"),
                "ticket_id": state.get("ticket_id"),
                "intent": state.get("intent"),
                "confidence": state.get("confidence"),
                "route": state.get("route"),
                "status": status,
                "retry_count": state.get("retry_count"),
                "requires_approval": state.get("requires_approval"),
                "approval_status": state.get("approval_status"),
                "pruned_chars": state.get("pruned_chars"),
                "citations_count": len(state.get("citations") or []),
                "node_timings": state.get("node_timings") or [],
                "final_response_preview": final_response[:200],
            }
            with p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        except OSError:
            pass
