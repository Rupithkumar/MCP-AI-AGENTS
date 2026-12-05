# Cited Multi-Agent Triage & Document Ops Platform (`cited-agent-ops`)

A stateful, auditable multi-agent operations platform uniting fine-tuned intent classification, standardized Model Context Protocol (MCP) tool servers, source-grounded RAG citations, structured invoice extraction, cyclic critic validation with bounded retries, Human-in-the-Loop (HITL) approval checkpoints, cross-session scoped memory, and a reproducible evaluation harness.

---

## Architecture & Control Flow

Every incoming support ticket and optional document attachment enters a typed `OpsState` (`TypedDict`) with append-only reducers (`Annotated[list[...], operator.add]`) for `citations`, `audit_log`, and `node_timings`, persisted step-by-step via SQLite checkpointing (`SqliteSaver`).

```text
Incoming Request (Ticket + Optional Document)
      │
      ▼
[1. Triage Node] ── Fine-tuned LoRA wrapper + deterministic confidence/safety guardrails
      │
      ├── billing + attachment & conf >= 0.70 ──► [2. Invoice MCP Tool] (doc:extract)
      ├── policy / general / low confidence   ──► [3. Cited RAG MCP Tool] (rag:read)
      └── adversarial / legal / fraud         ──► Direct Escalation ──────────────┐
                                                                                   │
      ┌──────────────◄── invalid & retries < max_retries (targeted feedback) ◄─┐  │
      ▼                                                                        │  │
[4. Critic / Verifier Node] ── Pydantic schema, line-item math & [DOC_ID] check┘  │
      │                                                                            │
      │ valid (or retry cap exhausted → escalated)                                 │
      ▼                                                                            ▼
[5. Approval Gate] ── Scoped vendor threshold + mutating-action detection
      │
      ├── mutating action ──► [HITL Interrupt / SQLite Checkpoint Pause]
      │                             │
      │                             ▼ (explicit approve / reject payload)
      └── read-only / escalated ──► [6. Finalize, Audit Log & JSONL Trace]
```

---

## Zero-Friction Quickstart (< 2 Minutes)

Runs out of the box in `local` mode using synthetic policies, sample invoices, and `.env.example` (only `pydantic>=2.7` is required for the core runtime):

```bash
# 1. Create virtual environment & install core package
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .

# 2. Launch the browser Operations Console (http://127.0.0.1:8080)
python -m src.cli ui

# 3. Or run the 3-scenario CLI demo (Policy RAG -> OCR Retry + HITL Approval -> Bounded Escalation)
python -m src.cli demo --auto-approve

# (Optional) Interactive HITL prompt:
python -m src.cli demo

# 3. Run all 20 unit & integration tests (Milestones 1–5)
python -m unittest discover -s tests -v

# 4. Run the 16-case evaluation harness & quantization/pruning benchmark
python -m src.evals.run_evals --benchmark
```

### Optional Production Extras & Remote HTTP MCP Servers

```bash
# Install optional LangGraph, FastMCP, FastAPI, PyTorch/PEFT, and dev tools
pip install -e ".[full,dev]"

# Launch Streamable HTTP MCP servers with Bearer token & scope enforcement
python -m src.mcp_servers.rag_server --transport http --port 8081
python -m src.mcp_servers.doc_server --transport http --port 8082

# Or start the containerized stack
docker compose up --build
```

---

## Repository Layout

```text
cited-agent-ops/
├── README.md                  # Architecture, quickstart, failure modes & benchmarks
├── pyproject.toml             # Pinned dependencies, optional extras, lint/test config
├── .env.example               # Local config & dummy scoped tokens (no real secrets)
├── Dockerfile                 # Reproducible container image
├── docker-compose.yml         # Local stack for HTTP MCP servers & demo runner
├── src/
│   ├── config.py              # Zero-dependency .env settings loader
│   ├── memory.py              # SQLite scoped user/vendor memory & context pruning
│   ├── cli.py                 # Zero-friction CLI demo, UI & eval launcher
│   ├── web_ui.py              # Local browser Operations Console & JSON API (port 8080)
│   ├── graph/
│   │   ├── state.py           # OpsState TypedDict & list-append reducers
│   │   ├── nodes.py           # Triage, Invoice MCP, Cited RAG, Critic, Approval & Finalize
│   │   └── workflow.py        # Graph engine, SqliteSaver, HITL pause/resume & LangGraph adapter
│   ├── mcp_servers/
│   │   ├── auth.py            # JSON-RPC 2.0 MCP registry, Streamable HTTP/SSE & Bearer scope auth
│   │   ├── rag_server.py      # Cited policy search MCP tool (scope: rag:read)
│   │   └── doc_server.py      # Structured invoice extraction MCP tool (scope: doc:extract)
│   ├── models/
│   │   ├── classifier.py      # LoRA/HF classifier wrapper + calibrated deterministic fallback
│   │   └── schemas.py         # Pydantic models for citations, invoices, critic & approvals
│   └── evals/
│       └── run_evals.py       # 16-case evaluation harness & trade-off benchmark
├── samples/
│   ├── policies/              # 4 indexed policy Markdown documents (POL-REFUND-01 .. POL-PRIV-04)
│   ├── invoices/              # 5 synthetic invoices (valid, small, OCR drift, corrupted, JSON)
│   └── eval_fixtures.json     # 16 curated test tickets (happy paths, edge cases & adversarial)
└── tests/
    ├── test_milestone1.py     # Typed state reducers & in-memory / file-backed SqliteSaver
    ├── test_milestone2.py     # Classifier thresholds, safe fallback & Cited RAG MCP server
    ├── test_milestone3.py     # Invoice extraction, Critic arithmetic checks & bounded retry cap
    ├── test_milestone4.py     # HITL pause/resume (approve/reject) & HTTP MCP 401/403 scope auth
    └── test_milestone5.py     # Context pruning, scoped vendor memory & reproducible eval suite
```

---

## Reproducible Benchmarks & Measured Trade-Offs

Evaluated across all 16 synthetic fixtures (`samples/eval_fixtures.json`) covering clean invoices, recoverable OCR arithmetic drift, corrupted unrecoverable scans, policy lookups, low-confidence ambiguity, ungrounded out-of-domain queries, and prompt-injection attempts:

| Metric | Measured Result |
| :--- | :---: |
| Unit & Integration Tests (`tests/test_milestone1..5.py`) | **20 / 20 passed** |
| Overall Evaluation Pass Rate | **100.0%** (16 / 16) |
| Intent Routing Accuracy | **100.0%** |
| Invoice Extraction Schema & Math Validity | **100.0%** |
| Source Citation Grounding Rate | **100.0%** |
| HITL Approval Gate Precision | **100.0%** |
| Bounded Retry Containment (`retry_count <= max_retries`) | **100.0%** |

### Precision & Context-Pruning Trade-Off Matrix

Reproduce with `python -m src.evals.run_evals --benchmark`:

| Profile | Route Acc (%) | Pass Rate (%) | Citation Rate (%) | Avg Retained Tool Chars | Est. Tokens Saved | p50 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32 + Unpruned (4000c)** | 100.0 | 100.0 | 100.0 | 819.6 | 0 | ~1.4 |
| **FP32 + Balanced Pruning (1200c)** | 100.0 | 100.0 | 100.0 | 794.2 | 101 | ~1.5 |
| **INT8 + Compact Pruning (700c)** | 100.0 | 100.0 | 100.0 | 560.4 | 1,036 | ~1.4 |
| **INT4 + Aggressive Pruning (350c)** | 100.0 | 100.0 | 100.0 | 275.9 | 2,174 | ~1.4 |

---

## Honest Failure Modes & Guardrails

1. **Low-Confidence & Ambiguous Triage:** Whenever `confidence < CONFIDENCE_THRESHOLD` (`0.70`) or class margin `< 0.12`, the router refuses to execute billing/document mutation pipelines and falls back to read-only cited RAG retrieval.
2. **Adversarial & High-Risk Escalation:** Prompt-injection patterns (`ignore previous instructions`, `bypass approval`), legal threats, and suspected fraud/breaches bypass automated tool execution and escalate directly to human operations with an audit record.
3. **Bounded Critic Retry Loops:** The Critic checks Pydantic schemas, per-line-item multiplication, subtotal summation, grand total math (`±$0.02`), and inline `[DOC_ID]` citations. Recoverable OCR math drift reconciles on retry 1, while structurally corrupted documents or ungrounded queries terminate cleanly once `retry_count == max_retries` (default `2`) instead of looping infinitely.
4. **Mandatory HITL Gates on Mutating Actions:** Invoice payments at or above `APPROVAL_AMOUNT_THRESHOLD` (default `$100`, overridable per vendor via `ScopedMemoryStore`), refunds, and external commitment dispatches pause execution (`status = awaiting_approval`), persist state to SQLite by `thread_id`, and resume only on an explicit `ApprovalDecision` (`approved=True` or `approved=False`).
5. **Scoped Streamable HTTP MCP Auth:** HTTP endpoints reject missing/invalid bearer tokens (`401 Unauthorized`) and out-of-scope tool calls (`403 Forbidden`, e.g., a `rag:read` token attempting `doc:extract`).
