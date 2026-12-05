"""Central configuration loader for cited-agent-ops."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(env_path: Path) -> None:
    """Minimal .env parser so configuration works with zero external dependencies."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


DEFAULT_API_TOKENS: dict[str, list[str]] = {
    "dev-full-token": ["rag:read", "doc:extract", "ops:approve"],
    "dev-rag-only-token": ["rag:read"],
    "dev-doc-only-token": ["doc:extract"],
}


@dataclass
class Settings:
    """Runtime settings for the Cited Multi-Agent Triage & Document Ops Platform."""

    ops_mode: str = "local"
    db_path: str = "./data/ops_checkpoints.db"
    memory_db_path: str = "./data/ops_memory.db"
    classifier_backend: str = "local_calibrated"
    lora_model_path: str = ""
    confidence_threshold: float = 0.70
    max_retries: int = 2
    approval_amount_threshold: float = 100.0
    context_prune_max_chars: int = 1500
    mcp_host: str = "127.0.0.1"
    mcp_rag_port: int = 8081
    mcp_doc_port: int = 8082
    mcp_api_tokens: dict[str, list[str]] = field(default_factory=lambda: dict(DEFAULT_API_TOKENS))
    trace_log_path: str = "./data/traces.jsonl"
    samples_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "samples")

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "Settings":
        project_root = Path(__file__).resolve().parent.parent
        _load_dotenv(env_file or (project_root / ".env"))
        if not (project_root / ".env").exists():
            _load_dotenv(project_root / ".env.example")

        tokens_raw = os.getenv("MCP_API_TOKENS_JSON", "")
        if tokens_raw:
            try:
                api_tokens = json.loads(tokens_raw)
            except json.JSONDecodeError:
                api_tokens = dict(DEFAULT_API_TOKENS)
        else:
            api_tokens = dict(DEFAULT_API_TOKENS)

        return cls(
            ops_mode=os.getenv("OPS_MODE", "local"),
            db_path=os.getenv("OPS_DB_PATH", "./data/ops_checkpoints.db"),
            memory_db_path=os.getenv("OPS_MEMORY_DB_PATH", "./data/ops_memory.db"),
            classifier_backend=os.getenv("CLASSIFIER_BACKEND", "local_calibrated"),
            lora_model_path=os.getenv("LORA_MODEL_PATH", ""),
            confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.70")),
            max_retries=int(os.getenv("MAX_RETRIES", "2")),
            approval_amount_threshold=float(os.getenv("APPROVAL_AMOUNT_THRESHOLD", "100.0")),
            context_prune_max_chars=int(os.getenv("CONTEXT_PRUNE_MAX_CHARS", "1500")),
            mcp_host=os.getenv("MCP_HOST", "127.0.0.1"),
            mcp_rag_port=int(os.getenv("MCP_RAG_PORT", "8081")),
            mcp_doc_port=int(os.getenv("MCP_DOC_PORT", "8082")),
            mcp_api_tokens=api_tokens,
            trace_log_path=os.getenv("TRACE_LOG_PATH", "./data/traces.jsonl"),
            samples_dir=project_root / "samples",
        )
