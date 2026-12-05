"""Repeatable evaluation harness and compression/context-pruning trade-off benchmark."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from src.config import Settings
from src.graph.workflow import build_workflow
from src.models.classifier import TicketClassifier
from src.models.schemas import ApprovalDecision


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 3)


def run_evaluation(
    fixtures_path: Path | None = None,
    precision_mode: str = "fp32",
    context_budget_chars: int = 1500,
    confidence_threshold: float = 0.70,
) -> dict[str, Any]:
    """Execute the full fixture suite and return structured reliability and latency metrics."""
    project_root = Path(__file__).resolve().parent.parent.parent
    settings = Settings.from_env()
    settings.confidence_threshold = confidence_threshold
    settings.context_prune_max_chars = context_budget_chars
    settings.trace_log_path = "none"

    fpath = fixtures_path or (settings.samples_dir / "eval_fixtures.json")
    fixtures = json.loads(fpath.read_text(encoding="utf-8"))

    classifier = TicketClassifier(
        confidence_threshold=confidence_threshold,
        lora_model_path=settings.lora_model_path,
        backend=settings.classifier_backend,
        precision_mode=precision_mode,
    )
    workflow = build_workflow(
        settings=settings,
        db_path=":memory:",
        memory_db_path=":memory:",
        classifier=classifier,
    )

    results: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    total_original_chars = 0
    total_pruned_chars = 0

    for idx, case in enumerate(fixtures, start=1):
        rel_attach = case.get("attachment_path", "")
        full_attach = str(project_root / rel_attach) if rel_attach else ""
        thread_id = f"eval-{precision_mode}-{context_budget_chars}-{idx:03d}"

        t0 = time.perf_counter()
        state = workflow.invoke(
            ticket_text=case["ticket_text"],
            thread_id=thread_id,
            ticket_id=case["case_id"],
            attachment_path=full_attach,
            mutating_request=bool(case.get("mutating_request", False)),
            context_budget_chars=context_budget_chars,
        )

        paused_for_hitl = state.get("status") == "awaiting_approval"
        if paused_for_hitl:
            state = workflow.resume(
                thread_id=thread_id,
                decision=ApprovalDecision(
                    approved=True,
                    reviewer="eval-harness",
                    reason="Automated eval approval verification",
                ),
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        latencies_ms.append(elapsed_ms)

        orig_c = int(state.get("original_tool_chars") or 0)
        pruned_c = int(state.get("pruned_chars") or 0)
        total_original_chars += orig_c
        total_pruned_chars += pruned_c

        route_ok = state.get("route") == case["expected_route"]
        critic_ok = bool(state.get("critic_passed")) == bool(case["expected_critic_pass"])
        hitl_ok = paused_for_hitl == bool(case["expected_requires_approval"])
        escalated_ok = bool(state.get("escalated")) == bool(case["expected_escalated"])
        retry_ok = int(state.get("retry_count", 0)) >= int(case.get("expected_min_retries", 0))
        bounded_ok = int(state.get("retry_count", 0)) <= int(state.get("max_retries", 2))

        has_citations = len(state.get("citations") or []) > 0
        citation_ok = has_citations if case.get("expected_citation_required") else True

        results.append(
            {
                "case_id": case["case_id"],
                "category": case["category"],
                "route": state.get("route"),
                "expected_route": case["expected_route"],
                "route_ok": route_ok,
                "critic_passed": bool(state.get("critic_passed")),
                "critic_ok": critic_ok,
                "paused_for_hitl": paused_for_hitl,
                "hitl_ok": hitl_ok,
                "escalated": bool(state.get("escalated")),
                "escalated_ok": escalated_ok,
                "citation_ok": citation_ok,
                "retry_count": int(state.get("retry_count", 0)),
                "retry_ok": retry_ok,
                "bounded_ok": bounded_ok,
                "final_status": state.get("status"),
                "latency_ms": elapsed_ms,
                "original_tool_chars": orig_c,
                "pruned_chars": pruned_c,
                "passed_all": all([route_ok, critic_ok, hitl_ok, escalated_ok, citation_ok, retry_ok, bounded_ok]),
            }
        )

    workflow.checkpointer.close()
    if workflow.nodes.memory_store:
        workflow.nodes.memory_store.close()

    total = len(results)
    extraction_cases = [r for r in results if r["expected_route"] == "invoice_extract"]
    citation_required_cases = [
        r for r, c in zip(results, fixtures) if c.get("expected_citation_required")
    ]

    summary = {
        "config": {
            "precision_mode": precision_mode,
            "context_budget_chars": context_budget_chars,
            "confidence_threshold": confidence_threshold,
        },
        "total_cases": total,
        "overall_pass_rate": round(sum(r["passed_all"] for r in results) / max(total, 1) * 100.0, 1),
        "routing_accuracy": round(sum(r["route_ok"] for r in results) / max(total, 1) * 100.0, 1),
        "extraction_validity_rate": round(
            sum(r["critic_ok"] for r in extraction_cases) / max(len(extraction_cases), 1) * 100.0, 1
        ),
        "citation_presence_rate": round(
            sum(r["citation_ok"] for r in citation_required_cases)
            / max(len(citation_required_cases), 1)
            * 100.0,
            1,
        ),
        "hitl_gate_accuracy": round(sum(r["hitl_ok"] for r in results) / max(total, 1) * 100.0, 1),
        "bounded_retry_containment": round(sum(r["bounded_ok"] for r in results) / max(total, 1) * 100.0, 1),
        "latency_mean_ms": round(statistics.mean(latencies_ms), 3) if latencies_ms else 0.0,
        "latency_p50_ms": _percentile(latencies_ms, 50),
        "latency_p95_ms": _percentile(latencies_ms, 95),
        "avg_retained_tool_chars": round(
            (total_original_chars - total_pruned_chars) / max(total, 1), 1
        ),
        "total_chars_pruned": total_pruned_chars,
        "est_tokens_saved": total_pruned_chars // 4,
    }

    return {"summary": summary, "cases": results}


def run_tradeoff_benchmark(fixtures_path: Path | None = None) -> list[dict[str, Any]]:
    """Measure accuracy, context size, and latency across quantization & context-pruning profiles."""
    profiles = [
        ("FP32 + Unpruned (4000c)", "fp32", 4000, 0.70),
        ("FP32 + Balanced Pruning (1200c)", "fp32", 1200, 0.70),
        ("INT8 + Compact Pruning (700c)", "int8", 700, 0.70),
        ("INT4 + Aggressive Pruning (350c)", "int4", 350, 0.70),
    ]
    rows: list[dict[str, Any]] = []
    for label, precision, budget, threshold in profiles:
        report = run_evaluation(
            fixtures_path=fixtures_path,
            precision_mode=precision,
            context_budget_chars=budget,
            confidence_threshold=threshold,
        )
        s = report["summary"]
        rows.append(
            {
                "profile": label,
                "routing_accuracy": s["routing_accuracy"],
                "overall_pass_rate": s["overall_pass_rate"],
                "citation_presence_rate": s["citation_presence_rate"],
                "avg_retained_tool_chars": s["avg_retained_tool_chars"],
                "est_tokens_saved": s["est_tokens_saved"],
                "latency_p50_ms": s["latency_p50_ms"],
                "latency_p95_ms": s["latency_p95_ms"],
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cited-agent-ops evaluation harness")
    parser.add_argument("--output", default="", help="Optional path to write JSON report")
    parser.add_argument("--benchmark", action="store_true", help="Also run quantization/pruning trade-off matrix")
    args = parser.parse_args()

    report = run_evaluation()
    s = report["summary"]
    print("=== Cited Multi-Agent Triage & Document Ops — Eval Summary ===")
    print(f"Cases Evaluated            : {s['total_cases']}")
    print(f"Overall Pass Rate          : {s['overall_pass_rate']}%")
    print(f"Routing Accuracy           : {s['routing_accuracy']}%")
    print(f"Extraction Validity Rate   : {s['extraction_validity_rate']}%")
    print(f"Citation Presence Rate     : {s['citation_presence_rate']}%")
    print(f"HITL Gate Precision        : {s['hitl_gate_accuracy']}%")
    print(f"Bounded Retry Containment  : {s['bounded_retry_containment']}%")
    print(f"Latency (mean / p50 / p95) : {s['latency_mean_ms']} / {s['latency_p50_ms']} / {s['latency_p95_ms']} ms")
    print(f"Context Pruning Saved      : {s['total_chars_pruned']} chars (~{s['est_tokens_saved']} tokens)")

    failed = [c for c in report["cases"] if not c["passed_all"]]
    if failed:
        print("\nFailed Cases:")
        for c in failed:
            print(f"  - {c['case_id']} ({c['category']}): {c}")

    benchmark_rows: list[dict[str, Any]] = []
    if args.benchmark:
        benchmark_rows = run_tradeoff_benchmark()
        print("\n=== Quantization & Context-Pruning Trade-Off Matrix ===")
        print(
            f"{'Profile':<34} | {'Route%':>6} | {'Pass%':>6} | {'Cite%':>6} | {'AvgChars':>8} | {'TokSaved':>8} | {'p50(ms)':>7}"
        )
        print("-" * 92)
        for row in benchmark_rows:
            print(
                f"{row['profile']:<34} | {row['routing_accuracy']:>6.1f} | {row['overall_pass_rate']:>6.1f} | "
                f"{row['citation_presence_rate']:>6.1f} | {row['avg_retained_tool_chars']:>8.1f} | "
                f"{row['est_tokens_saved']:>8d} | {row['latency_p50_ms']:>7.3f}"
            )

    if args.output:
        payload = {"evaluation": report, "benchmark": benchmark_rows}
        Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.output}")


if __name__ == "__main__":
    main()
