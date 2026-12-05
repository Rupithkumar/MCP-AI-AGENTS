"""Milestone 1 Tests: OpsState reducers and SqliteSaver in-memory & file-backed checkpointing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.graph.state import apply_state_update, initial_state
from src.graph.workflow import SqliteSaver, build_workflow


class TestMilestone1StateAndCheckpointing(unittest.TestCase):
    def test_list_append_reducers_accumulate_audit_log_and_citations(self) -> None:
        state = initial_state(thread_id="m1-reducer", ticket_text="What is our refund policy?")
        state = apply_state_update(state, {"audit_log": ["step-1"], "citations": [{"doc_id": "POL-1"}]})
        state = apply_state_update(state, {"audit_log": ["step-2"], "citations": [{"doc_id": "POL-2"}]})

        self.assertEqual(state["audit_log"], ["step-1", "step-2"])
        self.assertEqual([c["doc_id"] for c in state["citations"]], ["POL-1", "POL-2"])

    def test_in_memory_sqlite_checkpointing_records_steps(self) -> None:
        wf = build_workflow(db_path=":memory:", memory_db_path=":memory:")
        try:
            final_state = wf.invoke(
                thread_id="m1-mem-thread",
                ticket_text="What is our refund policy for annual plans?",
            )
            self.assertEqual(final_state["status"], "completed")
            self.assertGreaterEqual(len(final_state["audit_log"]), 4)

            loaded = wf.get_state("m1-mem-thread")
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["thread_id"], "m1-mem-thread")
            self.assertEqual(loaded["audit_log"], final_state["audit_log"])

            history = wf.get_history("m1-mem-thread")
            self.assertGreaterEqual(len(history), 4)
        finally:
            wf.checkpointer.close()
            if wf.nodes.memory_store:
                wf.nodes.memory_store.close()

    def test_file_backed_sqlite_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "checkpoints.db")
            wf1 = build_workflow(db_path=db_file, memory_db_path=":memory:")
            try:
                wf1.invoke(
                    thread_id="m1-file-thread",
                    ticket_text="What are the SLA targets for enterprise tickets?",
                )
            finally:
                wf1.checkpointer.close()
                if wf1.nodes.memory_store:
                    wf1.nodes.memory_store.close()

            reopened = SqliteSaver(db_file)
            try:
                latest = reopened.get_latest("m1-file-thread")
                self.assertIsNotNone(latest)
                self.assertEqual(latest["state"]["status"], "completed")
                self.assertTrue(any("[triage]" in e for e in latest["state"]["audit_log"]))
                self.assertTrue(any("[finalize]" in e for e in latest["state"]["audit_log"]))
            finally:
                reopened.close()


if __name__ == "__main__":
    unittest.main()
