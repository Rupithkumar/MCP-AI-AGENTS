# MCP AI Agents

A small collection of projects exploring the Model Context Protocol (MCP), tool-using agents and retrieval-augmented generation (RAG).

## Projects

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

## Try the demo

Use Python 3.10 or newer. From the repository root, move into the <code>mcp-rag-assistant</code> directory, install its requirements with <code>pip install -r requirements.txt</code>, then run <code>python -m agent.cli --demo</code>.

The demo runs without an API key. See the [project guide](mcp-rag-assistant/README.md) for interactive use, model configuration, evaluation commands, measured results and limitations.

## Repository layout

- <code>basic mcp ai agent/</code> — a basic agent connected to two servers
- <code>mcp-rag-assistant/</code> — document RAG assistant, MCP server, tests and evaluation tools

## Additional ML experiments

| Project | Evaluation |
| --- | --- |
| [Invoice reader](invoice-reader/README.md) | Field extraction, arithmetic checks, human-review rates and silent errors on synthetic invoices. |
| [LoRA ticket classifier](lora-ticket-classifier/README.md) | Compare supervised adapters, prompting and a TF-IDF baseline on support-ticket labels. |
| [Compression study](compression-study/README.md) | Compare model size, inference latency and accuracy across compression techniques. |

Each directory has an independent environment and test suite. Install its dependencies, then run `python -m pytest -q` from that project directory. CPU verification covered 12 basic-agent tests, 57 RAG tests, 29 invoice tests, 12 compression tests and 12 ticket-classifier tests. Hosted-provider tests use local fixtures. The GPU experiments have separate hardware requirements described in their guides.
