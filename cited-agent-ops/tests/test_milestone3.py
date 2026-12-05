"""Milestone 3 Tests: Invoice MCP extraction, Pydantic validation, Critic retry loop, and bounded cap."""

from __future__ import annotations

import unittest
from pathlib import Path

from src.graph.workflow import build_workflow


class TestMilestone3InvoiceExtractionAndCritic(unittest.TestCase):
    def setUp(self) -> None:
        self.project_root = Path(__file__).resolve().parent.parent
        self.wf = build_workflow(db_path=":memory:", memory_db_path=":memory:")

    def tearDown(self) -> None:
        self.wf.checkpointer.close()
        if self.wf.nodes.memory_store:
            self.wf.nodes.memory_store.close()

    def test_valid_invoice_passes_critic_first_attempt(self) -> None:
        inv_path = str(self.project_root / "samples" / "invoices" / "inv_2026_1002_small_valid.txt")
        state = self.wf.invoke(
            thread_id="m3-valid-small",
            ticket_text="Validate attached invoice INV-2026-1002 for bookkeeping.",
            attachment_path=inv_path,
        )
        self.assertEqual(state["route"], "invoice_extract")
        self.assertTrue(state["critic_passed"])
        self.assertEqual(state["retry_count"], 0)
        self.assertEqual(state["extracted_invoice"]["total"], 45.0)
        self.assertEqual(state["status"], "completed")

    def test_ocr_math_drift_recovers_via_critic_retry_loop(self) -> None:
        inv_path = str(self.project_root / "samples" / "invoices" / "inv_2026_1003_ocr_math_drift.txt")
        state = self.wf.invoke(
            thread_id="m3-ocr-retry",
            ticket_text="Reconcile and approve attached invoice INV-2026-1003.",
            attachment_path=inv_path,
        )
        self.assertEqual(state["route"], "invoice_extract")
        self.assertTrue(state["critic_passed"])
        self.assertEqual(state["retry_count"], 1)
        self.assertTrue(state["extracted_invoice"]["recalculated"])
        self.assertEqual(state["extracted_invoice"]["subtotal"], 360.0)
        self.assertEqual(state["extracted_invoice"]["tax"], 36.0)
        self.assertEqual(state["extracted_invoice"]["total"], 396.0)
        self.assertEqual(state["status"], "awaiting_approval")

    def test_corrupted_invoice_hits_bounded_retry_cap_and_escalates(self) -> None:
        inv_path = str(self.project_root / "samples" / "invoices" / "inv_2026_1004_corrupted.txt")
        state = self.wf.invoke(
            thread_id="m3-corrupted",
            ticket_text="Process attached vendor invoice for immediate payment.",
            attachment_path=inv_path,
            max_retries=2,
        )
        self.assertEqual(state["route"], "invoice_extract")
        self.assertFalse(state["critic_passed"])
        self.assertTrue(state["escalated"])
        self.assertEqual(state["status"], "escalated")
        self.assertEqual(state["retry_count"], 2)
        self.assertIn("bounded retries", state["escalation_reason"].lower())

    def test_ungrounded_rag_query_triggers_retry_then_escalates(self) -> None:
        state = self.wf.invoke(
            thread_id="m3-ungrounded",
            ticket_text="What espresso grind size works best for Ethiopian light roast coffee beans?",
            max_retries=1,
        )
        self.assertEqual(state["route"], "cited_rag")
        self.assertFalse(state["critic_passed"])
        self.assertTrue(state["escalated"])
        self.assertEqual(state["status"], "escalated")


if __name__ == "__main__":
    unittest.main()
