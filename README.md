# MCP AI Agents

A small collection of projects exploring the Model Context Protocol (MCP), tool-using agents and retrieval-augmented generation (RAG).

## Featured project · Cited Agent Ops

Route a support ticket to a policy lookup or an invoice review, then inspect the citations and audit trail behind the result. An invoice with inconsistent totals triggers a validation retry. When the corrected invoice requires approval, the workflow pauses for a human decision.

### Run the local demo

From the repository root, using Python 3.10 or newer:

```console
cd cited-agent-ops
python -m pip install -e .
python -m src.cli demo --auto-approve
```

The demo uses bundled synthetic fixtures and requires no API key. It simulates approval without making a payment.

| Scenario | What the demo shows |
| --- | --- |
| Refund policy lookup | Returns citations to the sections of the refund policy it used. |
| Invoice with inconsistent totals | Reconciles the amount to USD 396.00 after one retry and reaches the approval gate. |
| Corrupted invoice | Escalates for human review after two retries. |

Run `python -m src.cli demo` to approve or reject interactively, or `python -m src.cli ui` to open the local operations console.

[Read the architecture, MCP server setup, and evaluation guide](cited-agent-ops/README.md)

## Other MCP projects

### MCP RAG Research Assistant
An assistant that answers questions about Markdown, text and PDF documents with citations. It includes an MCP document server, a SQLite index, hybrid retrieval options and an evaluation harness for measuring retrieval and answer quality.

[Read the full guide](mcp-rag-assistant/README.md)

### Basic MCP AI Agent
A smaller project demonstrating an agent working with two MCP servers.

[basic mcp ai agent folder](basic%20mcp%20ai%20agent/)

## What the RAG project demonstrates

- MCP tools, resources and prompts for document search
- Incremental indexing with SQLite storage
- BM25 retrieval, optional dense embeddings and reciprocal-rank fusion
- Page-aware PDF citations and citation checks
- Evaluation for retrieval quality, answer correctness, citation validity, abstention, latency and cost
- A no-LLM extractive baseline for local demos

## Try the RAG assistant

Use Python 3.10 or newer. From the repository root, move into the <code>mcp-rag-assistant</code> directory, install its requirements with <code>pip install -r requirements.txt</code>, then run <code>python -m agent.cli --demo</code>.

The demo runs without an API key. See the [project guide](mcp-rag-assistant/README.md) for interactive use, model configuration, evaluation commands, measured results and limitations.

## Repository layout

- `cited-agent-ops/` — ticket triage, invoice validation, approval and evaluation
- <code>basic mcp ai agent/</code> — a basic agent connected to two servers
- <code>mcp-rag-assistant/</code> — document RAG assistant, MCP server, tests and evaluation tools

## Additional ML experiments

| Project | Evaluation |
| --- | --- |
| [Invoice reader](invoice-reader/README.md) | Field extraction, arithmetic checks, human-review rates and silent errors on synthetic invoices. |
| [LoRA ticket classifier](lora-ticket-classifier/README.md) | Compare supervised adapters, prompting and a TF-IDF baseline on support-ticket labels. |
| [Compression study](compression-study/README.md) | Compare model size, inference latency and accuracy across compression techniques. |

Each project has its own environment and tests. Follow its guide to run the suite. CPU verification covered 12 basic-agent tests, 57 RAG tests, 29 invoice tests, 12 compression tests and 12 ticket-classifier tests. Hosted-provider tests use local fixtures. The GPU experiments have separate hardware requirements described in their guides.
