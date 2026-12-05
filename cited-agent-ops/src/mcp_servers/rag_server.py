"""Cited RAG MCP Server wrapping policy/knowledge retrieval with source-grounded citations."""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import Settings
from src.mcp_servers.auth import MCPToolRegistry, MCPToolSpec, StreamableHTTPMCPServer
from src.models.schemas import Citation

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "i", "if", "in", "is", "it", "my", "of", "on", "or", "our",
    "please", "the", "their", "this", "to", "us", "we", "what", "when", "where",
    "which", "who", "with", "you", "your",
}


def _tokenize(text: str) -> list[str]:
    return [
        tok for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) > 1 and tok not in STOPWORDS
    ]


@dataclass
class IndexedChunk:
    doc_id: str
    title: str
    section: str
    text: str
    source_uri: str
    tokens: list[str]
    tf: Counter[str]


class CitedRAGIndex:
    """Lightweight BM25-style cited retrieval engine over local Markdown/text policy docs."""

    def __init__(self, docs_dir: Path) -> None:
        self.docs_dir = docs_dir
        self.chunks: list[IndexedChunk] = []
        self.df: Counter[str] = Counter()
        self.avg_doc_len: float = 1.0
        self._load_documents()

    def _load_documents(self) -> None:
        if not self.docs_dir.exists():
            return
        for path in sorted(self.docs_dir.glob("*.md")):
            raw = path.read_text(encoding="utf-8")
            doc_id = path.stem.upper()
            title = path.stem.replace("_", " ").title()
            lines = raw.splitlines()
            body_lines: list[str] = []

            for line in lines:
                if line.startswith("DOC_ID:"):
                    doc_id = line.split(":", 1)[1].strip()
                elif line.startswith("# "):
                    title = line[2:].strip()
                else:
                    body_lines.append(line)

            current_section = "Overview"
            buffer: list[str] = []
            sections: list[tuple[str, str]] = []

            for line in body_lines:
                if line.startswith("## "):
                    if buffer and "".join(buffer).strip():
                        sections.append((current_section, "\n".join(buffer).strip()))
                    current_section = line[3:].strip()
                    buffer = []
                else:
                    buffer.append(line)
            if buffer and "".join(buffer).strip():
                sections.append((current_section, "\n".join(buffer).strip()))

            for sec_name, sec_text in sections:
                tokens = _tokenize(f"{title} {sec_name} {sec_text}")
                if not tokens:
                    continue
                chunk = IndexedChunk(
                    doc_id=doc_id,
                    title=title,
                    section=sec_name,
                    text=sec_text,
                    source_uri=f"samples/policies/{path.name}#{sec_name.lower().replace(' ', '-')}",
                    tokens=tokens,
                    tf=Counter(tokens),
                )
                self.chunks.append(chunk)
                for tok in set(tokens):
                    self.df[tok] += 1

        if self.chunks:
            self.avg_doc_len = sum(len(c.tokens) for c in self.chunks) / len(self.chunks)

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.12,
    ) -> dict[str, Any]:
        q_tokens = _tokenize(query)
        if not q_tokens or not self.chunks:
            return {
                "query": query,
                "citations": [],
                "answer": "",
                "grounded": False,
            }

        n_docs = len(self.chunks)
        k1 = 1.4
        b = 0.75
        scored: list[tuple[float, IndexedChunk]] = []

        for chunk in self.chunks:
            bm25 = 0.0
            doc_len = len(chunk.tokens)
            for tok in q_tokens:
                freq = chunk.tf.get(tok, 0)
                if freq == 0:
                    continue
                idf = math.log(1.0 + (n_docs - self.df[tok] + 0.5) / (self.df[tok] + 0.5))
                denom = freq + k1 * (1.0 - b + b * (doc_len / max(self.avg_doc_len, 1.0)))
                bm25 += idf * (freq * (k1 + 1.0)) / denom

            overlap = len(set(q_tokens) & set(chunk.tokens)) / max(len(set(q_tokens)), 1)
            combined = bm25 * 0.75 + overlap * 1.25
            if combined > 0:
                scored.append((combined, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        if not scored:
            return {
                "query": query,
                "citations": [],
                "answer": "",
                "grounded": False,
            }

        citations: list[dict[str, Any]] = []
        answer_parts: list[str] = []
        for raw_score, chunk in scored[:top_k]:
            norm_score = round(1.0 - math.exp(-raw_score / 2.2), 4)
            if norm_score < min_score:
                continue
            snippet = " ".join(chunk.text.split())
            if len(snippet) > 360:
                snippet = snippet[:357].rstrip() + "..."
            citation = Citation(
                doc_id=chunk.doc_id,
                title=chunk.title,
                section=chunk.section,
                snippet=snippet,
                relevance_score=norm_score,
                source_uri=chunk.source_uri,
            )
            citations.append(citation.model_dump())
            answer_parts.append(f"[{chunk.doc_id} | {chunk.section}]: {snippet}")

        if not citations:
            return {
                "query": query,
                "citations": [],
                "answer": "",
                "grounded": False,
            }

        synthesized = "Grounded policy guidance:\n" + "\n".join(answer_parts)
        return {
            "query": query,
            "citations": citations,
            "answer": synthesized,
            "grounded": True,
        }


def create_rag_registry(policies_dir: Path | None = None) -> MCPToolRegistry:
    settings = Settings.from_env()
    docs_dir = policies_dir or (settings.samples_dir / "policies")
    index = CitedRAGIndex(docs_dir)
    registry = MCPToolRegistry(server_name="cited-rag-mcp-server", version="0.1.0")

    def _search_handler(args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query", "")).strip()
        top_k = int(args.get("top_k", 3))
        min_score = float(args.get("min_score", 0.12))
        return index.search(query=query, top_k=top_k, min_score=min_score)

    registry.register(
        MCPToolSpec(
            name="search_policy_docs",
            description="Search indexed policy & ops documents and return source-grounded citations.",
            required_scope="rag:read",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "User question or ticket query"},
                    "top_k": {"type": "integer", "default": 3, "minimum": 1, "maximum": 10},
                    "min_score": {"type": "number", "default": 0.12, "minimum": 0.0, "maximum": 1.0},
                },
                "required": ["query"],
            },
            handler=_search_handler,
        )
    )
    return registry


def create_fastmcp_server(policies_dir: Path | None = None) -> Any:
    """Optional official MCP SDK (FastMCP) adapter when `mcp` extra is installed."""
    from mcp.server.fastmcp import FastMCP

    registry = create_rag_registry(policies_dir)
    mcp = FastMCP("cited-rag-mcp-server")

    @mcp.tool()
    def search_policy_docs(query: str, top_k: int = 3, min_score: float = 0.12) -> dict[str, Any]:
        return registry.call_tool(
            "search_policy_docs",
            {"query": query, "top_k": top_k, "min_score": min_score},
        )

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Cited RAG MCP Server")
    parser.add_argument("--transport", choices=["http", "stdio"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()

    settings = Settings.from_env()
    registry = create_rag_registry(settings.samples_dir / "policies")

    if args.transport == "http":
        server = StreamableHTTPMCPServer(
            registry=registry,
            token_scopes=settings.mcp_api_tokens,
            host=args.host,
            port=args.port,
        )
        print(f"[rag_server] Listening on {server.url} (scope: rag:read)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.stop()
    else:
        import json

        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            _, response = registry.handle_jsonrpc(payload)
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
