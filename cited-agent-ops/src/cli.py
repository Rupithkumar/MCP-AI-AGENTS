"""Zero-friction CLI demo walkthrough and evaluation launcher for cited-agent-ops."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import Settings
from src.evals.run_evals import main as run_evals_main
from src.graph.workflow import build_workflow
from src.models.schemas import ApprovalDecision


def run_demo(auto_approve: bool = False) -> None:
    settings = Settings.from_env()
    project_root = Path(__file__).resolve().parent.parent
    workflow = build_workflow(settings=settings, db_path=":memory:", memory_db_path=":memory:")

    print("=" * 72)
    print("  Cited Multi-Agent Triage & Document Ops Platform — Zero-Friction Demo")
    print("=" * 72)

    print("\n[Scenario 1] Read-Only Policy Lookup (No HITL Pause)")
    s1 = workflow.invoke(
        thread_id="demo-policy-001",
        ticket_id="TKT-101",
        ticket_text="What is our refund policy and return window for annual subscriptions?",
    )
    print(f"  Route         : {s1['route']} (intent={s1['intent']}, conf={s1['confidence']:.2f})")
    print(f"  Critic Passed : {s1['critic_passed']} (retries={s1['retry_count']})")
    print(f"  Status        : {s1['status']}")
    cite_labels = [f"{c['doc_id']} ({c['section']})" for c in s1["citations"]]
    print(f"  Citations     : {cite_labels}")

    print("\n[Scenario 2] Vendor Invoice with OCR Math Drift -> Critic Retry -> HITL Approval Gate")
    inv_path = str(project_root / "samples" / "invoices" / "inv_2026_1003_ocr_math_drift.txt")
    s2 = workflow.invoke(
        thread_id="demo-invoice-002",
        ticket_id="TKT-102",
        ticket_text="Please reconcile and approve attached vendor invoice INV-2026-1003 for payment.",
        attachment_path=inv_path,
    )
    print(f"  Route           : {s2['route']} (intent={s2['intent']}, conf={s2['confidence']:.2f})")
    print(f"  Critic Passed   : {s2['critic_passed']} after retry_count={s2['retry_count']}")
    print(f"  Reconciled Total: {s2['extracted_invoice']['currency']} {s2['extracted_invoice']['total']:.2f}")
    print(f"  Paused Status   : {s2['status']} | Proposed Action: {s2['proposed_action']['summary']}")

    if auto_approve:
        decision = ApprovalDecision(
            approved=True,
            reviewer="demo-ops-lead",
            reason="Verified reconciled line-item math against PO",
        )
    else:
        ans = input("  Approve this mutating payment action? [y/N]: ").strip().lower()
        decision = ApprovalDecision(
            approved=ans in ("y", "yes"),
            reviewer="interactive-reviewer",
            reason="Interactive CLI approval" if ans in ("y", "yes") else "Rejected during interactive review",
        )

    s2_final = workflow.resume("demo-invoice-002", decision)
    print(f"  Final Status    : {s2_final['status']}")
    print(f"  Final Response  : {s2_final['final_response']}")
    print(f"  Audit Steps     : {len(s2_final['audit_log'])} entries recorded")

    print("\n[Scenario 3] Corrupted Invoice -> Bounded Retry Cap -> Clean Human Escalation")
    bad_inv = str(project_root / "samples" / "invoices" / "inv_2026_1004_corrupted.txt")
    s3 = workflow.invoke(
        thread_id="demo-corrupt-003",
        ticket_id="TKT-103",
        ticket_text="Process attached vendor invoice for wire payment.",
        attachment_path=bad_inv,
    )
    print(f"  Route             : {s3['route']} | Critic Passed: {s3['critic_passed']}")
    print(f"  Retries Attempted : {s3['retry_count']} (max_retries={s3['max_retries']})")
    print(f"  Final Status      : {s3['status']}")
    print(f"  Escalation Reason : {s3['escalation_reason']}")
    print("\nDemo complete.")

    workflow.checkpointer.close()
    if workflow.nodes.memory_store:
        workflow.nodes.memory_store.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="cited-agent-ops", description="Cited Multi-Agent Triage & Document Ops CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run the 3-scenario zero-friction walkthrough")
    demo_p.add_argument("--auto-approve", action="store_true", help="Non-interactive approval for CI/quick demos")

    sub.add_parser("eval", help="Run evaluation suite and benchmark matrix")

    ui_p = sub.add_parser("ui", help="Launch the local browser Operations Console")
    ui_p.add_argument("--host", default="127.0.0.1")
    ui_p.add_argument("--port", type=int, default=8080)

    args, remaining = parser.parse_known_args()
    if args.command == "demo":
        run_demo(auto_approve=args.auto_approve)
    elif args.command == "eval":
        import sys

        sys.argv = ["run_evals", "--benchmark", *remaining]
        run_evals_main()
    elif args.command == "ui":
        from src.web_ui import OpsWebUIServer

        server = OpsWebUIServer(host=args.host, port=args.port)
        print(f"[web_ui] Operations Console running at {server.url}", flush=True)
        print("Press Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.stop()
            server.workflow.checkpointer.close()
            if server.workflow.nodes.memory_store:
                server.workflow.nodes.memory_store.close()


if __name__ == "__main__":
    main()
