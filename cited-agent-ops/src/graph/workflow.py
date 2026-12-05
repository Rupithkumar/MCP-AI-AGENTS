"""Stateful workflow graph builder, conditional routers, SQLite checkpointer, and HITL interrupts."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import Settings
from src.graph.nodes import OpsNodes
from src.graph.state import OpsState, apply_state_update, initial_state
from src.mcp_servers.auth import MCPToolRegistry
from src.mcp_servers.doc_server import create_doc_registry
from src.mcp_servers.rag_server import create_rag_registry
from src.memory import ScopedMemoryStore
from src.models.classifier import TicketClassifier
from src.models.schemas import ApprovalDecision


class SqliteSaver:
    """SQLite-backed thread checkpointer supporting in-memory and file-backed persistence."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS checkpoints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                thread_id TEXT NOT NULL,
                step INTEGER NOT NULL,
                node_name TEXT NOT NULL,
                next_node TEXT,
                state_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_checkpoints_thread ON checkpoints(thread_id, step)"
        )
        self._conn.commit()

    def put(
        self,
        thread_id: str,
        step: int,
        node_name: str,
        next_node: str | None,
        state: OpsState,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT INTO checkpoints (thread_id, step, node_name, next_node, state_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (thread_id, step, node_name, next_node, json.dumps(dict(state)), now),
        )
        self._conn.commit()

    def get_latest(self, thread_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            """
            SELECT step, node_name, next_node, state_json, created_at
            FROM checkpoints
            WHERE thread_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (thread_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "thread_id": thread_id,
            "step": row[0],
            "node_name": row[1],
            "next_node": row[2],
            "state": OpsState(**json.loads(row[3])),
            "created_at": row[4],
        }

    def get_history(self, thread_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT step, node_name, next_node, state_json, created_at
            FROM checkpoints
            WHERE thread_id = ?
            ORDER BY id ASC
            """,
            (thread_id,),
        ).fetchall()
        return [
            {
                "thread_id": thread_id,
                "step": r[0],
                "node_name": r[1],
                "next_node": r[2],
                "state": OpsState(**json.loads(r[3])),
                "created_at": r[4],
            }
            for r in rows
        ]

    def close(self) -> None:
        self._conn.close()


def route_after_triage(state: OpsState) -> str:
    route = state.get("route", "cited_rag")
    if route == "escalate":
        return "approval_gate"
    if route == "invoice_extract":
        return "invoice_extract"
    return "cited_rag"


def route_after_critic(state: OpsState) -> str:
    if state.get("critic_passed") or state.get("escalated"):
        return "approval_gate"
    retry_count = int(state.get("retry_count", 0))
    max_retries = int(state.get("max_retries", 2))
    if retry_count <= max_retries:
        return "invoice_extract" if state.get("route") == "invoice_extract" else "cited_rag"
    return "approval_gate"


def route_after_approval(state: OpsState) -> str:
    if state.get("requires_approval") and state.get("approval_status") == "pending":
        return "__interrupt__"
    return "finalize"


class OpsWorkflow:
    """Directed stateful graph with cyclic critic retries, SQLite checkpointing, and HITL interrupts."""

    def __init__(
        self,
        nodes: OpsNodes,
        checkpointer: SqliteSaver,
        max_graph_steps: int = 25,
    ) -> None:
        self.nodes = nodes
        self.checkpointer = checkpointer
        self.max_graph_steps = max_graph_steps
        self._node_map = {
            "triage": nodes.triage_node,
            "invoice_extract": nodes.invoice_extract_node,
            "cited_rag": nodes.cited_rag_node,
            "critic": nodes.critic_node,
            "approval_gate": nodes.approval_gate_node,
            "finalize": nodes.finalize_node,
        }

    def _next_node(self, current_node: str, state: OpsState) -> str | None:
        if current_node == "triage":
            return route_after_triage(state)
        if current_node in ("invoice_extract", "cited_rag"):
            return "critic"
        if current_node == "critic":
            return route_after_critic(state)
        if current_node == "approval_gate":
            return route_after_approval(state)
        if current_node == "finalize":
            return None
        raise ValueError(f"Unknown node: {current_node}")

    def _run_loop(
        self,
        thread_id: str,
        state: OpsState,
        start_node: str,
        start_step: int = 0,
    ) -> OpsState:
        current_node: str | None = start_node
        step = start_step

        for _ in range(self.max_graph_steps):
            if current_node is None:
                break
            node_fn = self._node_map[current_node]
            partial = node_fn(state)
            state = apply_state_update(state, partial)
            step += 1

            next_node = self._next_node(current_node, state)
            self.checkpointer.put(
                thread_id=thread_id,
                step=step,
                node_name=current_node,
                next_node=next_node,
                state=state,
            )

            if next_node == "__interrupt__":
                return state
            current_node = next_node

        return state

    def invoke(
        self,
        ticket_text: str,
        thread_id: str,
        ticket_id: str = "TKT-001",
        user_id: str = "",
        vendor_id: str = "",
        attachment_path: str = "",
        attachment_text: str = "",
        mutating_request: bool = False,
        max_retries: int | None = None,
        context_budget_chars: int | None = None,
    ) -> OpsState:
        state = initial_state(
            thread_id=thread_id,
            ticket_text=ticket_text,
            ticket_id=ticket_id,
            user_id=user_id,
            vendor_id=vendor_id,
            attachment_path=attachment_path,
            attachment_text=attachment_text,
            mutating_request=mutating_request,
            max_retries=self.nodes.settings.max_retries if max_retries is None else max_retries,
            context_budget_chars=(
                self.nodes.settings.context_prune_max_chars
                if context_budget_chars is None
                else context_budget_chars
            ),
        )
        return self._run_loop(thread_id=thread_id, state=state, start_node="triage", start_step=0)

    def get_state(self, thread_id: str) -> OpsState | None:
        latest = self.checkpointer.get_latest(thread_id)
        return latest["state"] if latest else None

    def get_history(self, thread_id: str) -> list[dict[str, Any]]:
        return self.checkpointer.get_history(thread_id)

    def resume(self, thread_id: str, decision: ApprovalDecision) -> OpsState:
        latest = self.checkpointer.get_latest(thread_id)
        if latest is None:
            raise KeyError(f"No checkpoint found for thread_id={thread_id!r}")
        if latest["next_node"] != "__interrupt__":
            raise RuntimeError(
                f"Thread {thread_id!r} is not paused at an approval interrupt (next_node={latest['next_node']!r})."
            )

        resumed_state = apply_state_update(
            latest["state"],
            {
                "approval_status": "approved" if decision.approved else "rejected",
                "approval_reviewer": decision.reviewer,
                "approval_reason": decision.reason,
                "status": "running",
                "audit_log": [
                    f"[hitl_resume] approved={decision.approved} reviewer={decision.reviewer} "
                    f"reason={decision.reason or 'n/a'}"
                ],
            },
        )
        return self._run_loop(
            thread_id=thread_id,
            state=resumed_state,
            start_node="approval_gate",
            start_step=int(latest["step"]),
        )


def build_workflow(
    settings: Settings | None = None,
    db_path: str | None = None,
    memory_db_path: str | None = None,
    classifier: TicketClassifier | None = None,
    rag_registry: MCPToolRegistry | None = None,
    doc_registry: MCPToolRegistry | None = None,
) -> OpsWorkflow:
    cfg = settings or Settings.from_env()
    clf = classifier or TicketClassifier(
        confidence_threshold=cfg.confidence_threshold,
        lora_model_path=cfg.lora_model_path,
        backend=cfg.classifier_backend,
    )
    rag_reg = rag_registry or create_rag_registry(cfg.samples_dir / "policies")
    doc_reg = doc_registry or create_doc_registry()
    mem_store = ScopedMemoryStore(memory_db_path or cfg.memory_db_path)
    checkpointer = SqliteSaver(db_path or cfg.db_path)
    nodes = OpsNodes(
        settings=cfg,
        classifier=clf,
        rag_registry=rag_reg,
        doc_registry=doc_reg,
        memory_store=mem_store,
    )
    return OpsWorkflow(nodes=nodes, checkpointer=checkpointer)


def build_langgraph_workflow(
    settings: Settings | None = None,
    db_path: str = ":memory:",
) -> Any:
    """Optional LangGraph StateGraph compiler when `langgraph` extra is installed."""
    from langgraph.checkpoint.sqlite import SqliteSaver as LSqliteSaver
    from langgraph.graph import END, START, StateGraph

    cfg = settings or Settings.from_env()
    nodes = OpsNodes(
        settings=cfg,
        classifier=TicketClassifier(
            confidence_threshold=cfg.confidence_threshold,
            lora_model_path=cfg.lora_model_path,
        ),
        rag_registry=create_rag_registry(cfg.samples_dir / "policies"),
        doc_registry=create_doc_registry(),
        memory_store=ScopedMemoryStore(":memory:"),
    )

    builder = StateGraph(OpsState)
    builder.add_node("triage", nodes.triage_node)
    builder.add_node("invoice_extract", nodes.invoice_extract_node)
    builder.add_node("cited_rag", nodes.cited_rag_node)
    builder.add_node("critic", nodes.critic_node)
    builder.add_node("approval_gate", nodes.approval_gate_node)
    builder.add_node("finalize", nodes.finalize_node)

    builder.add_edge(START, "triage")
    builder.add_conditional_edges(
        "triage",
        route_after_triage,
        {
            "invoice_extract": "invoice_extract",
            "cited_rag": "cited_rag",
            "approval_gate": "approval_gate",
        },
    )
    builder.add_edge("invoice_extract", "critic")
    builder.add_edge("cited_rag", "critic")
    builder.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "invoice_extract": "invoice_extract",
            "cited_rag": "cited_rag",
            "approval_gate": "approval_gate",
        },
    )
    builder.add_edge("approval_gate", "finalize")
    builder.add_edge("finalize", END)

    conn = sqlite3.connect(db_path, check_same_thread=False)
    return builder.compile(
        checkpointer=LSqliteSaver(conn),
        interrupt_before=["finalize"],
    )
