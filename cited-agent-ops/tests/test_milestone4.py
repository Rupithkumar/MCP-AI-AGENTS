"""Milestone 4 Tests: HITL pause/resume (approve & reject) and Streamable HTTP MCP bearer/scope auth."""

from __future__ import annotations

import unittest
from pathlib import Path

from src.config import DEFAULT_API_TOKENS
from src.graph.workflow import build_workflow
from src.mcp_servers.auth import StreamableHTTPMCPClient, StreamableHTTPMCPServer
from src.mcp_servers.doc_server import create_doc_registry
from src.mcp_servers.rag_server import create_rag_registry
from src.models.schemas import ApprovalDecision


class TestMilestone4HITLAndScopedHTTPMCP(unittest.TestCase):
    def setUp(self) -> None:
        self.project_root = Path(__file__).resolve().parent.parent

    def test_hitl_pause_inspect_and_resume_approved(self) -> None:
        wf = build_workflow(db_path=":memory:", memory_db_path=":memory:")
        try:
            inv_path = str(self.project_root / "samples" / "invoices" / "inv_2026_1001_valid.txt")
            paused = wf.invoke(
                thread_id="m4-hitl-approve",
                ticket_text="Please approve and schedule payment for attached invoice INV-2026-1001.",
                attachment_path=inv_path,
            )
            self.assertEqual(paused["status"], "awaiting_approval")
            self.assertTrue(paused["requires_approval"])
            self.assertEqual(paused["approval_status"], "pending")

            checkpoint = wf.get_state("m4-hitl-approve")
            self.assertIsNotNone(checkpoint)
            self.assertEqual(checkpoint["status"], "awaiting_approval")

            resumed = wf.resume(
                "m4-hitl-approve",
                ApprovalDecision(approved=True, reviewer="finance-lead", reason="PO matched"),
            )
            self.assertEqual(resumed["status"], "completed_approved")
            self.assertEqual(resumed["approval_status"], "approved")
            self.assertIn("APPROVED & EXECUTED", resumed["final_response"])
        finally:
            wf.checkpointer.close()
            if wf.nodes.memory_store:
                wf.nodes.memory_store.close()

    def test_hitl_pause_and_resume_rejected(self) -> None:
        wf = build_workflow(db_path=":memory:", memory_db_path=":memory:")
        try:
            inv_path = str(self.project_root / "samples" / "invoices" / "inv_2026_1005_enterprise.json")
            paused = wf.invoke(
                thread_id="m4-hitl-reject",
                ticket_text="Approve wire payment for attached enterprise invoice INV-2026-1005.",
                attachment_path=inv_path,
            )
            self.assertEqual(paused["status"], "awaiting_approval")

            resumed = wf.resume(
                "m4-hitl-reject",
                ApprovalDecision(approved=False, reviewer="finance-controller", reason="Missing PO sign-off"),
            )
            self.assertEqual(resumed["status"], "completed_rejected")
            self.assertEqual(resumed["approval_status"], "rejected")
            self.assertIn("ACTION REJECTED", resumed["final_response"])
        finally:
            wf.checkpointer.close()
            if wf.nodes.memory_store:
                wf.nodes.memory_store.close()

    def test_streamable_http_mcp_bearer_and_scope_enforcement(self) -> None:
        rag_registry = create_rag_registry(self.project_root / "samples" / "policies")
        doc_registry = create_doc_registry()

        rag_server = StreamableHTTPMCPServer(
            registry=rag_registry,
            token_scopes=DEFAULT_API_TOKENS,
            host="127.0.0.1",
            port=0,
        )
        doc_server = StreamableHTTPMCPServer(
            registry=doc_registry,
            token_scopes=DEFAULT_API_TOKENS,
            host="127.0.0.1",
            port=0,
        )
        rag_server.start_background()
        doc_server.start_background()

        try:
            no_auth = StreamableHTTPMCPClient(rag_server.url, bearer_token=None)
            status, body = no_auth.call_tool("search_policy_docs", {"query": "refund policy"})
            self.assertEqual(status, 401)
            self.assertIn("error", body)

            bad_auth = StreamableHTTPMCPClient(rag_server.url, bearer_token="invalid-secret")
            status, body = bad_auth.call_tool("search_policy_docs", {"query": "refund policy"})
            self.assertEqual(status, 401)

            wrong_scope = StreamableHTTPMCPClient(rag_server.url, bearer_token="dev-doc-only-token")
            status, body = wrong_scope.call_tool("search_policy_docs", {"query": "refund policy"})
            self.assertEqual(status, 403)
            self.assertIn("Insufficient scope", body["error"]["message"])

            rag_client = StreamableHTTPMCPClient(rag_server.url, bearer_token="dev-rag-only-token")
            status, body = rag_client.call_tool("search_policy_docs", {"query": "refund policy"}, sse=True)
            self.assertEqual(status, 200)
            self.assertTrue(body["result"]["structuredContent"]["grounded"])

            rag_calling_doc = StreamableHTTPMCPClient(doc_server.url, bearer_token="dev-rag-only-token")
            status, _ = rag_calling_doc.call_tool("extract_invoice", {"document_text": "Vendor: Acme"})
            self.assertEqual(status, 403)

            doc_client = StreamableHTTPMCPClient(doc_server.url, bearer_token="dev-doc-only-token")
            inv_text = (self.project_root / "samples" / "invoices" / "inv_2026_1002_small_valid.txt").read_text(encoding="utf-8")
            status, body = doc_client.call_tool("extract_invoice", {"document_text": inv_text})
            self.assertEqual(status, 200)
            self.assertEqual(body["result"]["structuredContent"]["invoice"]["invoice_number"], "INV-2026-1002")
        finally:
            rag_server.stop()
            doc_server.stop()


if __name__ == "__main__":
    unittest.main()
