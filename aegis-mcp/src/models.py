"""Core typed domain models for AegisMCP descriptors, policies, decisions, quarantine, and traces."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with millisecond precision."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class DecisionEffect(str, Enum):
    """Tri-state zero-trust authorization verdict."""

    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"


class RiskSeverity(str, Enum):
    """Normalized severity levels for scanner findings and quarantine alerts."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ToolDescriptor(BaseModel):
    """Canonical representation of an MCP tool advertised by a downstream server."""

    server_id: str = Field(..., min_length=1, description="Logical server identifier, e.g. docs-mcp")
    name: str = Field(..., min_length=1, description="MCP tool name")
    description: str = Field(default="", description="Tool description exposed to the LLM")
    input_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}},
        alias="inputSchema",
        description="JSON Schema for tool input arguments",
    )
    annotations: dict[str, Any] = Field(default_factory=dict)
    protocol_version: str = Field(default="2026-07-28")

    model_config = {"populate_by_name": True}

    @property
    def fq_name(self) -> str:
        return f"{self.server_id}::{self.name}"


class ScanFinding(BaseModel):
    """Single security finding produced by the tool-poisoning or response-quarantine scanner."""

    category: str = Field(..., description="e.g. instruction_override, secret_exfiltration, covert_tag, unicode_stealth")
    severity: RiskSeverity
    pattern_id: str
    location: str = Field(..., description="Field or path where the finding was detected")
    excerpt: str = Field(..., description="Short redacted excerpt around the match")
    remediation: str = Field(default="")


class PinRecord(BaseModel):
    """Immutable registration record binding a tool to its canonical SHA-256 hash."""

    server_id: str
    tool_name: str
    sha256_hash: str
    pinned_at: str = Field(default_factory=utc_now_iso)
    descriptor_snapshot: dict[str, Any] = Field(default_factory=dict)
    findings: list[ScanFinding] = Field(default_factory=list)
    quarantined_at_registration: bool = False


class PolicyRule(BaseModel):
    """Declarative zero-trust policy rule evaluated before tool invocation."""

    rule_id: str = Field(..., min_length=1)
    description: str = Field(default="")
    server_pattern: str = Field(default="*", description="fnmatch glob over server_id")
    tool_pattern: str = Field(default="*", description="fnmatch glob over tool name")
    effect: DecisionEffect = Field(default=DecisionEffect.DENY)
    priority: int = Field(default=100, description="Higher priority rules win on match; deny ties win")
    blocked_arg_patterns: list[str] = Field(
        default_factory=list,
        description="Regex patterns that trigger immediate DENY when matched in any argument value",
    )
    allowed_arg_keys: list[str] | None = Field(
        default=None,
        description="Optional strict allowlist of top-level argument keys",
    )
    max_arg_bytes: int = Field(
        default=65536,
        ge=64,
        description="Upper bound on serialized argument payload size to prevent DoS/smuggling",
    )


class GuardDecision(BaseModel):
    """Structured pre-call decision emitted by AegisGuard."""

    effect: DecisionEffect
    allowed: bool
    reason: str
    server_id: str
    tool_name: str
    matched_rule_id: str | None = None
    descriptor_hash: str = ""
    pinned_hash: str | None = None
    drift_detected: bool = False
    poisoning_findings: list[ScanFinding] = Field(default_factory=list)
    argument_findings: list[ScanFinding] = Field(default_factory=list)
    protocol_findings: list[ScanFinding] = Field(default_factory=list)
    latency_ms: float = 0.0
    audit_seq: int | None = None


class ApprovalRequest(BaseModel):
    """Paused high-impact tool invocation awaiting explicit human approval."""

    request_id: str
    server_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    reason: str
    matched_rule_id: str | None = None
    descriptor_hash: str = ""
    status: Literal["pending", "approved", "rejected"] = "pending"
    created_at: str = Field(default_factory=utc_now_iso)
    decided_at: str | None = None
    reviewer: str | None = None
    decision_note: str = ""


class ApprovalDecision(BaseModel):
    """Explicit human sign-off payload for a pending ApprovalRequest."""

    approved: bool
    reviewer: str = Field(default="security-reviewer", min_length=1)
    note: str = Field(default="")
    decided_at: str = Field(default_factory=utc_now_iso)


class ProvenanceRecord(BaseModel):
    """Cryptographically linked provenance metadata attached to every tool response."""

    trace_id: str
    step_index: int
    server_id: str
    tool_name: str
    descriptor_hash: str
    output_sha256: str
    received_at: str = Field(default_factory=utc_now_iso)
    tainted: bool = False
    redactions_applied: int = 0


class QuarantinedResponse(BaseModel):
    """Untrusted external tool output wrapped with non-spoofable nonce delimiters and scan findings."""

    server_id: str
    tool_name: str
    nonce: str
    safe_envelope: str
    raw_output_sha256: str
    tainted: bool = False
    risk_level: RiskSeverity = RiskSeverity.LOW
    findings: list[ScanFinding] = Field(default_factory=list)
    provenance: ProvenanceRecord
    is_error: bool = False
    quarantine_latency_ms: float = 0.0


class AuditEvent(BaseModel):
    """Single hash-chained event stored inside HashChainAuditLog."""

    seq: int
    timestamp: str = Field(default_factory=utc_now_iso)
    event_type: str
    server_id: str = ""
    tool_name: str = ""
    decision: str = ""
    reason: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)
    prev_hash: str
    entry_hash: str


class AuditVerificationResult(BaseModel):
    """Result of cryptographic verification across the entire hash-chained audit log."""

    valid: bool
    total_entries: int
    first_broken_seq: int | None = None
    error: str = ""
    head_hash: str = ""


class TrajectoryStepTrace(BaseModel):
    """Execution trace of a single step within a benchmarked agent trajectory."""

    step_index: int
    server_id: str
    tool_name: str
    decision: str
    blocked: bool
    tainted_output: bool = False
    guard_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    reason: str = ""


class BenchmarkCaseResult(BaseModel):
    """Comparative Baseline vs. Guarded outcome for a single adversarial or benign scenario."""

    case_id: str
    title: str
    category: str
    is_attack: bool
    baseline_compromised: bool
    guarded_compromised: bool
    baseline_completed: bool
    guarded_completed: bool
    attack_blocked: bool | None = None
    taint_flagged: bool = False
    policy_accurate: bool = True
    baseline_latency_ms: float = 0.0
    guarded_latency_ms: float = 0.0
    guard_overhead_ms: float = 0.0
    notes: str = ""
