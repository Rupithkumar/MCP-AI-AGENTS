"""Tamper-evident SHA-256 hash-chained audit log with JSONL persistence and chain verification."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

from src.models import AuditEvent, AuditVerificationResult, utc_now_iso

GENESIS_HASH = "0" * 64


def canonical_json(obj: Any) -> str:
    """Produce deterministic canonical JSON bytes for cryptographic hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def compute_entry_hash(
    seq: int,
    timestamp: str,
    event_type: str,
    server_id: str,
    tool_name: str,
    decision: str,
    reason: str,
    payload: dict[str, Any],
    prev_hash: str,
) -> str:
    """Compute SHA-256 link hash binding all event fields and the previous entry hash."""
    material = canonical_json(
        {
            "seq": seq,
            "timestamp": timestamp,
            "event_type": event_type,
            "server_id": server_id,
            "tool_name": tool_name,
            "decision": decision,
            "reason": reason,
            "payload": payload,
            "prev_hash": prev_hash,
        }
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class HashChainAuditLog:
    """Append-only, thread-safe SHA-256 hash chain for zero-trust MCP auditability.

    Supports purely in-memory operation or durable append-only JSONL persistence.
    Any post-hoc modification, deletion, insertion, or reordering of entries is
    detected deterministically by ``verify_chain()``.
    """

    def __init__(self, log_path: str | Path | None = None) -> None:
        self.log_path: Path | None = Path(log_path) if log_path else None
        self._lock = threading.Lock()
        self._entries: list[AuditEvent] = []

        if self.log_path is not None and self.log_path.exists():
            self._load_from_disk()

    def _load_from_disk(self) -> None:
        assert self.log_path is not None
        loaded: list[AuditEvent] = []
        for raw_line in self.log_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            loaded.append(AuditEvent(**json.loads(line)))
        self._entries = loaded

    @property
    def entries(self) -> list[AuditEvent]:
        with self._lock:
            return list(self._entries)

    @property
    def head_hash(self) -> str:
        with self._lock:
            return self._entries[-1].entry_hash if self._entries else GENESIS_HASH

    def append(
        self,
        event_type: str,
        server_id: str = "",
        tool_name: str = "",
        decision: str = "",
        reason: str = "",
        payload: dict[str, Any] | None = None,
    ) -> AuditEvent:
        """Append a new cryptographically chained event to the log."""
        safe_payload = payload or {}
        with self._lock:
            seq = len(self._entries) + 1
            prev_hash = self._entries[-1].entry_hash if self._entries else GENESIS_HASH
            timestamp = utc_now_iso()
            entry_hash = compute_entry_hash(
                seq=seq,
                timestamp=timestamp,
                event_type=event_type,
                server_id=server_id,
                tool_name=tool_name,
                decision=decision,
                reason=reason,
                payload=safe_payload,
                prev_hash=prev_hash,
            )
            event = AuditEvent(
                seq=seq,
                timestamp=timestamp,
                event_type=event_type,
                server_id=server_id,
                tool_name=tool_name,
                decision=decision,
                reason=reason,
                payload=safe_payload,
                prev_hash=prev_hash,
                entry_hash=entry_hash,
            )
            self._entries.append(event)

            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(event.model_dump_json() + "\n")

            return event

    def verify_chain(self) -> AuditVerificationResult:
        """Recompute every SHA-256 link from genesis and flag the first corrupted sequence."""
        with self._lock:
            entries = list(self._entries)

        expected_prev = GENESIS_HASH
        for idx, ev in enumerate(entries, start=1):
            if ev.seq != idx:
                return AuditVerificationResult(
                    valid=False,
                    total_entries=len(entries),
                    first_broken_seq=idx,
                    error=f"Sequence gap or reordering at index {idx}: found seq={ev.seq}.",
                    head_hash=entries[-1].entry_hash if entries else GENESIS_HASH,
                )

            if ev.prev_hash != expected_prev:
                return AuditVerificationResult(
                    valid=False,
                    total_entries=len(entries),
                    first_broken_seq=ev.seq,
                    error=(
                        f"Broken prev_hash link at seq={ev.seq}: expected {expected_prev[:12]}..., "
                        f"found {ev.prev_hash[:12]}...."
                    ),
                    head_hash=entries[-1].entry_hash if entries else GENESIS_HASH,
                )

            recomputed = compute_entry_hash(
                seq=ev.seq,
                timestamp=ev.timestamp,
                event_type=ev.event_type,
                server_id=ev.server_id,
                tool_name=ev.tool_name,
                decision=ev.decision,
                reason=ev.reason,
                payload=ev.payload,
                prev_hash=ev.prev_hash,
            )
            if recomputed != ev.entry_hash:
                return AuditVerificationResult(
                    valid=False,
                    total_entries=len(entries),
                    first_broken_seq=ev.seq,
                    error=(
                        f"Tampered entry detected at seq={ev.seq}: recomputed hash "
                        f"{recomputed[:12]}... != stored {ev.entry_hash[:12]}...."
                    ),
                    head_hash=entries[-1].entry_hash if entries else GENESIS_HASH,
                )
            expected_prev = ev.entry_hash

        return AuditVerificationResult(
            valid=True,
            total_entries=len(entries),
            first_broken_seq=None,
            error="",
            head_hash=expected_prev,
        )

    @classmethod
    def verify_jsonl_file(cls, log_path: str | Path) -> AuditVerificationResult:
        """Load and cryptographically verify a persisted JSONL audit file."""
        p = Path(log_path)
        if not p.exists():
            return AuditVerificationResult(
                valid=False,
                total_entries=0,
                first_broken_seq=1,
                error=f"Audit file not found: {log_path}",
            )
        return cls(log_path=p).verify_chain()
