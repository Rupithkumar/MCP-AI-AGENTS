"""Cross-session scoped memory store and deterministic context pruning utilities."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class PruneResult:
    """Metrics and text produced by pruning an oversized tool output."""

    text: str
    original_chars: int
    pruned_chars: int
    was_pruned: bool

    @property
    def chars_saved(self) -> int:
        return max(0, self.original_chars - self.pruned_chars)

    @property
    def est_tokens_saved(self) -> int:
        return self.chars_saved // 4


def prune_tool_output(
    text: str,
    max_chars: int = 1500,
    preserve_tail_chars: int = 220,
) -> PruneResult:
    """Trim oversized tool payloads before they enter prompt or checkpoint context.

    Preserves the leading structured summary/citations and the trailing metadata footer
    while excising middle verbosity to prevent context-window bloat and runaway token costs.
    """
    original_len = len(text)
    if max_chars <= 0 or original_len <= max_chars:
        return PruneResult(
            text=text,
            original_chars=original_len,
            pruned_chars=original_len,
            was_pruned=False,
        )

    marker = "\n... [pruned {removed} chars to enforce context budget] ...\n"
    safe_tail = min(preserve_tail_chars, max(0, max_chars // 4))
    head_budget = max(80, max_chars - safe_tail - 64)
    removed = original_len - head_budget - safe_tail
    pruned = text[:head_budget].rstrip() + marker.format(removed=removed)
    if safe_tail > 0:
        pruned += text[-safe_tail:].lstrip()

    return PruneResult(
        text=pruned,
        original_chars=original_len,
        pruned_chars=len(pruned),
        was_pruned=True,
    )


class ScopedMemoryStore:
    """SQLite-backed cross-session memory for scoped user and vendor preferences."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scoped_memory (
                scope_type TEXT NOT NULL,
                scope_id TEXT NOT NULL,
                key TEXT NOT NULL,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (scope_type, scope_id, key)
            )
            """
        )
        self._conn.commit()

    def set_preference(
        self,
        scope_type: str,
        scope_id: str,
        key: str,
        value: Any,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT INTO scoped_memory (scope_type, scope_id, key, value_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(scope_type, scope_id, key)
            DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
            """,
            (scope_type, scope_id, key, json.dumps(value), now),
        )
        self._conn.commit()

    def get_preferences(self, scope_type: str, scope_id: str) -> dict[str, Any]:
        cursor = self._conn.execute(
            "SELECT key, value_json FROM scoped_memory WHERE scope_type = ? AND scope_id = ?",
            (scope_type, scope_id),
        )
        return {row[0]: json.loads(row[1]) for row in cursor.fetchall()}

    def load_context(
        self,
        user_id: str | None = None,
        vendor_id: str | None = None,
    ) -> dict[str, Any]:
        context: dict[str, Any] = {}
        if user_id:
            prefs = self.get_preferences("user", user_id)
            if prefs:
                context["user"] = prefs
        if vendor_id:
            prefs = self.get_preferences("vendor", vendor_id)
            if prefs:
                context["vendor"] = prefs
        return context

    def close(self) -> None:
        self._conn.close()
