"""Milestone 5 Tests: Cross-session scoped memory, context pruning, and reproducible eval harness."""

from __future__ import annotations

import unittest
from pathlib import Path

from src.evals.run_evals import run_evaluation, run_tradeoff_benchmark
from src.graph.workflow import build_workflow
from src.memory import prune_tool_output


class TestMilestone5MemoryPruningAndEvals(unittest.TestCase):
    def test_context_pruning_enforces_budget_and_tracks_savings(self) -> None:
        verbose_text = "HEADER: Invoice Summary\n" + ("Detailed log line. " * 250) + "\nFOOTER: Citation POL-FIN-02"
        res = prune_tool_output(verbose_text, max_chars=500)
        self.assertTrue(res.was_pruned)
        self.assertLessEqual(res.pruned_chars, 520)
        self.assertGreater(res.chars_saved, 3000)
        self.assertIn("HEADER: Invoice Summary", res.text)
        self.assertIn("FOOTER: Citation POL-FIN-02", res.text)

    def test_scoped_memory_customizes_vendor_approval_threshold(self) -> None:
        wf = build_workflow(db_path=":memory:", memory_db_path=":memory:")
        try:
            assert wf.nodes.memory_store is not None
            wf.nodes.memory_store.set_preference("vendor", "northwind", "approval_threshold", 25.0)

            inv_path = str(Path(__file__).resolve().parent.parent / "samples" / "invoices" / "inv_2026_1002_small_valid.txt")
            state = wf.invoke(
                thread_id="m5-vendor-pref",
                ticket_text="Validate attached invoice INV-2026-1002 for bookkeeping.",
                vendor_id="northwind",
                attachment_path=inv_path,
            )
            self.assertEqual(state["memory_context"]["vendor"]["approval_threshold"], 25.0)
            self.assertEqual(state["status"], "awaiting_approval")
        finally:
            wf.checkpointer.close()
            if wf.nodes.memory_store:
                wf.nodes.memory_store.close()

    def test_full_evaluation_suite_meets_reliability_targets(self) -> None:
        report = run_evaluation()
        summary = report["summary"]
        self.assertEqual(summary["total_cases"], 16)
        self.assertEqual(summary["routing_accuracy"], 100.0)
        self.assertEqual(summary["extraction_validity_rate"], 100.0)
        self.assertEqual(summary["citation_presence_rate"], 100.0)
        self.assertEqual(summary["hitl_gate_accuracy"], 100.0)
        self.assertEqual(summary["bounded_retry_containment"], 100.0)
        self.assertEqual(summary["overall_pass_rate"], 100.0)

    def test_tradeoff_benchmark_produces_measurable_rows(self) -> None:
        rows = run_tradeoff_benchmark()
        self.assertEqual(len(rows), 4)
        self.assertGreater(rows[-1]["est_tokens_saved"], rows[0]["est_tokens_saved"])


if __name__ == "__main__":
    unittest.main()
