"""Integration tests for the Apple-inspired local Web Operations Console (src/web_ui.py)."""

from __future__ import annotations

import json
import unittest
import urllib.request

from src.graph.workflow import build_workflow
from src.web_ui import OpsWebUIServer


class TestOpsWebUI(unittest.TestCase):
    def setUp(self) -> None:
        self.wf = build_workflow(db_path=":memory:", memory_db_path=":memory:")
        self.server = OpsWebUIServer(workflow=self.wf, host="127.0.0.1", port=0)
        self.server.start_background()

    def tearDown(self) -> None:
        self.server.stop()
        self.wf.checkpointer.close()
        if self.wf.nodes.memory_store:
            self.wf.nodes.memory_store.close()

    def _get(self, path: str) -> tuple[int, str]:
        with urllib.request.urlopen(f"{self.server.url}{path}", timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")

    def _post(self, path: str, payload: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            f"{self.server.url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_dashboard_html_and_samples(self) -> None:
        status, html = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("Cited Agent Ops", html)
        self.assertIn("Human Approval Required", html)
        self.assertIn("glass-surface", html)

        status, raw = self._get("/api/samples")
        self.assertEqual(status, 200)
        data = json.loads(raw)
        self.assertGreaterEqual(len(data["invoices"]), 5)
        self.assertGreaterEqual(len(data["presets"]), 5)

    def test_ticket_run_hitl_pause_and_resume_approve(self) -> None:
        status, run_res = self._post(
            "/api/tickets/run",
            {
                "ticket_text": "Reconcile and approve attached invoice INV-2026-1003 for payment.",
                "sample_invoice": "inv_2026_1003_ocr_math_drift.txt",
            },
        )
        self.assertEqual(status, 200)
        state = run_res["state"]
        self.assertEqual(state["status"], "awaiting_approval")
        self.assertEqual(state["retry_count"], 1)
        self.assertEqual(state["extracted_invoice"]["total"], 396.0)

        tid = state["thread_id"]
        status, decision_res = self._post(
            f"/api/threads/{tid}/decision",
            {"approved": True, "reviewer": "ui-reviewer", "reason": "Verified math"},
        )
        self.assertEqual(status, 200)
        final_state = decision_res["state"]
        self.assertEqual(final_state["status"], "completed_approved")
        self.assertIn("APPROVED & EXECUTED", final_state["final_response"])

    def test_vendor_memory_override_list_and_eval_endpoint(self) -> None:
        status, mem_res = self._post(
            "/api/memory/vendor",
            {"vendor_id": "northwind", "approval_threshold": 20.0},
        )
        self.assertEqual(status, 200)
        self.assertEqual(mem_res["approval_threshold"], 20.0)

        status, raw = self._get("/api/memory/vendors")
        self.assertEqual(status, 200)
        vendors = json.loads(raw)["vendors"]
        self.assertEqual(len(vendors), 1)
        self.assertEqual(vendors[0]["vendor_id"], "northwind")
        self.assertEqual(vendors[0]["approval_threshold"], 20.0)

        status, run_res = self._post(
            "/api/tickets/run",
            {
                "ticket_text": "Validate attached invoice INV-2026-1002 for bookkeeping.",
                "sample_invoice": "inv_2026_1002_small_valid.txt",
                "vendor_id": "northwind",
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(run_res["state"]["status"], "awaiting_approval")

        status, eval_res = self._post("/api/evals/run", {})
        self.assertEqual(status, 200)
        self.assertEqual(eval_res["evaluation"]["summary"]["overall_pass_rate"], 100.0)
        self.assertEqual(len(eval_res["benchmark"]), 4)


if __name__ == "__main__":
    unittest.main()
