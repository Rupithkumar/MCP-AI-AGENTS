# MCP AI Agents

A collection of projects exploring the Model Context Protocol (MCP), tool-using agents, retrieval-augmented generation (RAG), and evaluation.

## Featured MCP projects

### AegisMCP — Zero-Trust MCP Runtime Guard

A protocol-boundary proxy for MCP clients and servers. AegisMCP pins tool descriptors with SHA-256, checks calls against configurable policies, supports human approval for selected actions, quarantines untrusted tool output, and records events in a verifiable hash-chained audit log. It also includes an adversarial trajectory benchmark and a local security console.

The project currently includes in-process, stdio, Streamable HTTP, and optional MCP Python SDK integration paths. See the [AegisMCP guide](aegis-mcp/README.md) for its architecture, policy format, integration details, benchmark scenarios, and limitations.

#### Run the AegisMCP demo

From the repository root, with Python 3.10 or newer:

```console
cd aegis-mcp
python -m pip install -e .
python -m src.cli demo
```

Run `python -m src.cli benchmark` for the bundled adversarial evaluation, `python -m unittest discover -s tests -v` for the test suite, or `python -m src.cli ui` to launch the local console at `http://127.0.0.1:8090`. Optional MCP SDK and development dependencies are installed with `python -m pip install -e ".[mcp,dev]"`.

AegisMCP is an experimental security layer. Review its policies and integration behavior for your environment; it should not be treated as the only protection around sensitive tools.

### Cited Agent Ops

Route a support ticket to a policy lookup or an invoice review, then inspect the citations and audit trail behind the result. An invoice with inconsistent totals triggers a validation retry. When the corrected invoice requires approval, the workflow pauses for a human decision.

From the repository root:

```console
cd cited-agent-ops
python -m pip install -e .
python -m src.cli demo --auto-approve
```

The demo uses bundled synthetic fixtures and requires no API key. It simulates approval without making a payment. Run `python -m src.cli demo` for an interactive approval decision or `python -m src.cli ui` to open the local operations console.

[Read the Cited Agent Ops architecture, MCP server setup, and evaluation guide](cited-agent-ops/README.md).

## Other MCP projects

### MCP RAG Research Assistant

An assistant that answers questions about Markdown, text and PDF documents with citations. It includes an MCP document server, a SQLite index, hybrid retrieval options, and an evaluation harness for retrieval and answer quality.

[Read the full guide](mcp-rag-assistant/README.md).

### Basic MCP AI Agent

A smaller project demonstrating an agent working with two MCP servers.

[basic mcp ai agent folder](basic%20mcp%20ai%20agent/).

## What the RAG project demonstrates

- MCP tools, resources and prompts for document search
- Incremental indexing with SQLite storage
- BM25 retrieval, optional dense embeddings and reciprocal-rank fusion
- Page-aware PDF citations and citation checks
- Evaluation for retrieval quality, answer correctness, citation validity, abstention, latency and cost
- A no-LLM extractive baseline for local demos

## Try the RAG assistant

Use Python 3.10 or newer. From the repository root, move into the `mcp-rag-assistant` directory, install its requirements with `pip install -r requirements.txt`, then run `python -m agent.cli --demo`.

The demo runs without an API key. See the [project guide](mcp-rag-assistant/README.md) for interactive use, model configuration, evaluation commands, measured results, and limitations.

## Repository layout

- `aegis-mcp/` — MCP runtime security proxy, policies, console, and adversarial evaluations
- `cited-agent-ops/` — ticket triage, invoice validation, human approval, and evaluation
- `basic mcp ai agent/` — a basic agent connected to two servers
- `mcp-rag-assistant/` — document RAG assistant, MCP server, tests, and evaluation tools

## Additional ML experiments

| Project | Evaluation |
| --- | --- |
| [Invoice reader](invoice-reader/README.md) | Field extraction, arithmetic checks, human-review rates, and silent errors on synthetic invoices. |
| [LoRA ticket classifier](lora-ticket-classifier/README.md) | Compare supervised adapters, prompting, and a TF-IDF baseline on support-ticket labels. |
| [Compression study](compression-study/README.md) | Compare model size, inference latency, and accuracy across compression techniques. |

Each project has its own environment and tests; follow its guide for setup and verification. Hosted-provider tests use local fixtures. GPU experiments have separate hardware requirements described in their guides.
