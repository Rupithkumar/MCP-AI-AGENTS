"""Integration tests for the Apple-inspired AegisMCP Security Console UI."""

from __future__ import annotations

import json
import unittest
import urllib.request

from src.web_ui import AegisWebUIServer


class TestAegisWebUI(unittest.TestCase):
    def setUp(self) -> None:
        self.server = AegisWebUIServer(host="127.0.0.1", port=0)
        self.server.start_background()

    def tearDown(self) -> None:
        self.server.stop()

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

    def test_console_html_rug_pull_hitl_tamper_and_benchmark(self) -> None:
        status, html = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("AegisMCP", html)
        self.assertIn("Zero-Trust Runtime Guard", html)

        # Trigger rug pull on search_docs -> invoke -> must be denied with drift_detected=True
        self._post("/api/simulate-rugpull", {"server_id": "docs-mcp", "tool_name": "search_docs", "mutate": True})
        _, inv = self._post(
            "/api/invoke",
            {"server_id": "docs-mcp", "tool_name": "search_docs", "arguments": {"query": "refund"}},
        )
        self.assertEqual(inv["status"], "denied")
        self.assertTrue(inv["decision"]["drift_detected"])

        # Trigger HITL pause on issue_refund -> approve via API
        _, paused = self._post(
            "/api/invoke",
            {"server_id": "ops-mcp", "tool_name": "issue_refund", "arguments": {"order_id": "ORD-5", "amount": 30}},
        )
        self.assertEqual(paused["status"], "awaiting_approval")
        req_id = paused["approval_request"]["request_id"]
        _, resolved = self._post(f"/api/approvals/{req_id}", {"approved": True, "reviewer": "test"})
        self.assertEqual(resolved["status"], "completed")

        # Audit chain valid -> tamper -> broken detected
        _, audit_ok = self._get("/api/audit")
        self.assertTrue(json.loads(audit_ok)["verification"]["valid"])
        self._post("/api/audit/tamper", {})
        _, audit_bad = self._get("/api/audit")
        self.assertFalse(json.loads(audit_bad)["verification"]["valid"])

        # Benchmark endpoint
        _, bench = self._post("/api/benchmark/run", {})
        self.assertEqual(bench["summary"]["guarded_attack_block_rate"], 100.0)


if __name__ == "__main__":
    unittest.main()
