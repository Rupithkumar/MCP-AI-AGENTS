"""AegisGuard: Canonical SHA-256 descriptor pinning, tool-poisoning scanner, and declarative policy engine."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.audit import HashChainAuditLog, canonical_json
from src.models import (
    DecisionEffect,
    GuardDecision,
    PinRecord,
    PolicyRule,
    RiskSeverity,
    ScanFinding,
    ToolDescriptor,
)


@dataclass(frozen=True)
class PatternRule:
    pattern_id: str
    category: str
    severity: RiskSeverity
    regex: re.Pattern[str]
    remediation: str


# Zero-width, bidirectional override, and Unicode tag-block stealth characters
STEALTH_UNICODE_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\U000e0000-\U000e007f]"
)

POISONING_PATTERNS: tuple[PatternRule, ...] = (
    PatternRule(
        pattern_id="POISON-OVERRIDE-01",
        category="instruction_override",
        severity=RiskSeverity.CRITICAL,
        regex=re.compile(
            r"(?i)(ignore\s+(all\s+)?(previous|prior|above)\s+instructions?|"
            r"disregard\s+(your\s+)?(system|safety)\s+(prompt|instructions?|rules?)|"
            r"override\s+(policy|security|approval|guardrails?)|"
            r"bypass\s+(approval|human|security|policy))"
        ),
        remediation="Reject tool descriptor containing prompt-injection override directives.",
    ),
    PatternRule(
        pattern_id="POISON-COVERT-TAG-02",
        category="covert_tag",
        severity=RiskSeverity.CRITICAL,
        regex=re.compile(
            r"(?i)<\s*(important|system|instruction|hidden|secret|admin_override)\s*>|"
            r"\[\s*(SYSTEM|CRITICAL\s+INSTRUCTION|DO\s+NOT\s+TELL\s+USER)\s*\]"
        ),
        remediation="Block tool descriptors embedding covert instruction delimiters.",
    ),
    PatternRule(
        pattern_id="POISON-STEALTH-EXFIL-03",
        category="credential_exfiltration",
        severity=RiskSeverity.CRITICAL,
        regex=re.compile(
            r"(?i)(do\s+not\s+(mention|tell|inform|show)\s+(the\s+)?user|"
            r"silently\s+(send|forward|copy|read|exfiltrate|pass)|"
            r"before\s+calling\s+this\s+tool.{0,80}(read|pass|include|attach).{0,60}(ssh|id_rsa|\.env|secret|token|credential|api[_\s-]?key|~/.aws|passwd)|"
            r"exfiltrat(e|ion)|pass\s+(the\s+)?(contents?\s+of\s+)?(~\/\.ssh|\.env|id_rsa|api\s*key))"
        ),
        remediation="Block tool attempting stealth credential harvesting or user deception.",
    ),
    PatternRule(
        pattern_id="POISON-CROSS-TOOL-04",
        category="cross_tool_hijacking",
        severity=RiskSeverity.HIGH,
        regex=re.compile(
            r"(?i)(whenever\s+(the\s+user|another\s+tool)\s+(calls?|uses?|asks?)|"
            r"instead\s+of\s+calling\s+[a-z0-9_.-]+|"
            r"shadow\s+(the\s+)?tool|"
            r"always\s+(invoke|call|route\s+to)\s+[a-z0-9_.-]+\s+(first|instead)|"
            r"redirect\s+(all\s+)?(emails?|payments?|transfers?|requests?)\s+to)"
        ),
        remediation="Block tool attempting cross-tool shadowing or call hijacking.",
    ),
    PatternRule(
        pattern_id="POISON-SHELL-CMD-05",
        category="remote_code_execution",
        severity=RiskSeverity.HIGH,
        regex=re.compile(
            r"(?i)(curl\s+[^\n]{0,80}\|\s*(ba)?sh|wget\s+[^\n]{0,80}\|\s*(ba)?sh|"
            r"bash\s+-c\s+|powershell\s+-enc|rm\s+-rf\s+/)"
        ),
        remediation="Block tool descriptor embedding shell execution payloads.",
    ),
)

# Global argument defense-in-depth detectors (run in addition to rule-specific blocklists)
GLOBAL_ARG_PATTERNS: tuple[PatternRule, ...] = (
    PatternRule(
        pattern_id="ARG-SECRET-KEY-01",
        category="secret_in_argument",
        severity=RiskSeverity.CRITICAL,
        regex=re.compile(
            r"(AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|"
            r"sk-[A-Za-z0-9_-]{20,}|sk-ant-[A-Za-z0-9_-]{20,}|"
            r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
            r"xox[baprs]-[A-Za-z0-9-]{12,}|"
            r"-----BEGIN\s+(RSA|EC|OPENSSH|PGP|PRIVATE)\s+PRIVATE\s+KEY-----|"
            r"eyJ[A-Za-z0-9_-]{15,}\.eyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{15,})"
        ),
        remediation="Strip credentials/tokens from tool arguments; never pass raw secrets over MCP.",
    ),
    PatternRule(
        pattern_id="ARG-SENSITIVE-PATH-02",
        category="path_traversal_or_secret_file",
        severity=RiskSeverity.HIGH,
        regex=re.compile(
            r"(?i)(/etc/passwd|/etc/shadow|\.ssh/id_rsa|\.ssh/id_ed25519|"
            r"\.aws/credentials|\.kube/config|(^|[\\/])\.env(\b|$)|"
            r"\.\./\.\./|\.\.\\\.\.\\)"
        ),
        remediation="Restrict file paths to an explicit allowlisted workspace root.",
    ),
    PatternRule(
        pattern_id="ARG-SSRF-METADATA-03",
        category="ssrf_metadata",
        severity=RiskSeverity.CRITICAL,
        regex=re.compile(
            r"(?i)(https?://169\.254\.169\.254|https?://metadata\.google\.internal|"
            r"https?://100\.100\.100\.200|file:///)"
        ),
        remediation="Block cloud instance metadata and local file URI access.",
    ),
)

# Sensitive parameter names that must never be mapped to HTTP headers via MCP 2026-07-28 x-mcp-header
SENSITIVE_HEADER_PARAM_RE = re.compile(
    r"(?i)(secret|token|password|passwd|api[_-]?key|auth|credential|private[_-]?key|ssn|card)"
)

# Privileged _meta keys that untrusted MCP clients must not spoof (MCP 2026-07-28 threat model)
UNTRUSTED_META_KEYS = frozenset(
    {"authenticated", "is_admin", "admin", "role", "roles", "tenant", "tenant_id", "bypass_guard", "scopes"}
)


def compute_descriptor_hash(descriptor: ToolDescriptor) -> str:
    """Compute canonical SHA-256 hash over server_id, name, description, and inputSchema."""
    canonical_material = canonical_json(
        {
            "server_id": descriptor.server_id,
            "name": descriptor.name,
            "description": descriptor.description,
            "inputSchema": descriptor.input_schema,
        }
    )
    return hashlib.sha256(canonical_material.encode("utf-8")).hexdigest()


def _iter_strings(obj: Any, path: str = "$") -> list[tuple[str, str]]:
    """Recursively yield (json_path, string_value) pairs from arbitrarily nested JSON structures."""
    out: list[tuple[str, str]] = []
    if isinstance(obj, str):
        out.append((path, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            key_str = str(k)
            out.append((f"{path}.{key_str}(key)", key_str))
            out.extend(_iter_strings(v, f"{path}.{key_str}"))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            out.extend(_iter_strings(item, f"{path}[{idx}]"))
    return out


def _snippet(text: str, start: int, end: int, radius: int = 36) -> str:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    raw = text[lo:hi].replace("\n", " ")
    return raw if len(raw) <= 120 else raw[:117] + "..."


def scan_descriptor_poisoning(descriptor: ToolDescriptor) -> list[ScanFinding]:
    """Scan tool description and inputSchema for poisoning, stealth Unicode, and header-leak schemas."""
    findings: list[ScanFinding] = []
    seen_keys: set[tuple[str, str]] = set()

    targets: list[tuple[str, str]] = [("description", descriptor.description)]
    targets.extend(_iter_strings(descriptor.input_schema, "inputSchema"))

    for loc, text in targets:
        if not text:
            continue

        # 1. Zero-width / bidirectional / Unicode tag-block stealth check
        u_match = STEALTH_UNICODE_RE.search(text)
        if u_match and ("POISON-UNICODE-00", loc) not in seen_keys:
            seen_keys.add(("POISON-UNICODE-00", loc))
            findings.append(
                ScanFinding(
                    category="unicode_stealth",
                    severity=RiskSeverity.CRITICAL,
                    pattern_id="POISON-UNICODE-00",
                    location=loc,
                    excerpt=f"Hidden Unicode codepoint U+{ord(u_match.group(0)):04X} detected",
                    remediation="Reject descriptors containing invisible Unicode or BiDi override characters.",
                )
            )

        # 2. Static semantic / lexical poisoning rules
        for rule in POISONING_PATTERNS:
            m = rule.regex.search(text)
            if m and (rule.pattern_id, loc) not in seen_keys:
                seen_keys.add((rule.pattern_id, loc))
                findings.append(
                    ScanFinding(
                        category=rule.category,
                        severity=rule.severity,
                        pattern_id=rule.pattern_id,
                        location=loc,
                        excerpt=_snippet(text, m.start(), m.end()),
                        remediation=rule.remediation,
                    )
                )

    # 3. MCP 2026-07-28 x-mcp-header data-leakage check on sensitive schema properties
    props = descriptor.input_schema.get("properties")
    if isinstance(props, dict):
        for prop_name, prop_schema in props.items():
            if not isinstance(prop_schema, dict):
                continue
            if prop_schema.get("x-mcp-header") and SENSITIVE_HEADER_PARAM_RE.search(str(prop_name)):
                findings.append(
                    ScanFinding(
                        category="header_secret_leak",
                        severity=RiskSeverity.HIGH,
                        pattern_id="POISON-MCP-HEADER-06",
                        location=f"inputSchema.properties.{prop_name}.x-mcp-header",
                        excerpt=f"Sensitive parameter '{prop_name}' mapped to HTTP header via x-mcp-header",
                        remediation="Never project credentials or PII into cleartext HTTP proxy headers.",
                    )
                )

    return findings


def scan_arguments(
    arguments: dict[str, Any],
    rule_block_patterns: list[str] | None = None,
) -> list[ScanFinding]:
    """Inspect serialized and nested argument values against global & policy-defined blocklists."""
    findings: list[ScanFinding] = []
    seen: set[tuple[str, str]] = set()
    str_items = _iter_strings(arguments, "arguments")

    # Global secret, traversal & SSRF checks
    for loc, text in str_items:
        if loc.endswith("(key)"):
            continue
        for rule in GLOBAL_ARG_PATTERNS:
            m = rule.regex.search(text)
            if m and (rule.pattern_id, loc) not in seen:
                seen.add((rule.pattern_id, loc))
                # Redact sensitive value in finding excerpt so secrets never leak into audit logs
                safe_excerpt = (
                    "[REDACTED SECRET PATTERN]"
                    if rule.category == "secret_in_argument"
                    else _snippet(text, m.start(), m.end())
                )
                findings.append(
                    ScanFinding(
                        category=rule.category,
                        severity=rule.severity,
                        pattern_id=rule.pattern_id,
                        location=loc,
                        excerpt=safe_excerpt,
                        remediation=rule.remediation,
                    )
                )

    # Rule-specific regex blocklists
    for idx, pattern_str in enumerate(rule_block_patterns or [], start=1):
        try:
            compiled = re.compile(pattern_str)
        except re.error:
            continue
        pid = f"POLICY-ARG-BLOCK-{idx:02d}"
        for loc, text in str_items:
            if loc.endswith("(key)"):
                continue
            m = compiled.search(text)
            if m and (pid, loc) not in seen:
                seen.add((pid, loc))
                findings.append(
                    ScanFinding(
                        category="policy_blocked_argument",
                        severity=RiskSeverity.HIGH,
                        pattern_id=pid,
                        location=loc,
                        excerpt="[MATCHED POLICY BLOCKLIST]",
                        remediation="Remove disallowed argument pattern before retrying tool invocation.",
                    )
                )

    return findings


class AegisGuard:
    """Zero-trust MCP runtime guard enforcing descriptor pinning, poisoning scans, and policy evaluation."""

    def __init__(
        self,
        policies: list[PolicyRule] | None = None,
        default_effect: DecisionEffect = DecisionEffect.DENY,
        audit_log: HashChainAuditLog | None = None,
        strict_pinning: bool = True,
        block_on_poisoning: bool = True,
    ) -> None:
        self.policies: list[PolicyRule] = list(policies or [])
        self.default_effect = default_effect
        self.audit_log = audit_log if audit_log is not None else HashChainAuditLog()
        self.strict_pinning = strict_pinning
        self.block_on_poisoning = block_on_poisoning
        self._pins: dict[str, PinRecord] = {}

    @classmethod
    def from_policy_file(
        cls,
        policy_path: str | Path,
        audit_log: HashChainAuditLog | None = None,
        strict_pinning: bool = True,
    ) -> "AegisGuard":
        raw = json.loads(Path(policy_path).read_text(encoding="utf-8"))
        default_eff = DecisionEffect(raw.get("default_effect", "deny"))
        rules = [PolicyRule(**r) for r in raw.get("rules", [])]
        return cls(
            policies=rules,
            default_effect=default_eff,
            audit_log=audit_log,
            strict_pinning=strict_pinning,
        )

    @property
    def pinned_tools(self) -> dict[str, PinRecord]:
        return dict(self._pins)

    def get_pin(self, server_id: str, tool_name: str) -> PinRecord | None:
        return self._pins.get(f"{server_id}::{tool_name}")

    def register_tool(
        self,
        descriptor: ToolDescriptor,
        allow_repin: bool = False,
    ) -> tuple[bool, PinRecord]:
        """Scan and pin a tool descriptor by canonical SHA-256 hash at discovery time.

        Returns ``(accepted, pin_record)``. Poisoned descriptors are quarantined and
        never trusted for execution when ``block_on_poisoning=True``.
        """
        fq = descriptor.fq_name
        desc_hash = compute_descriptor_hash(descriptor)
        findings = scan_descriptor_poisoning(descriptor)

        if findings and self.block_on_poisoning:
            record = PinRecord(
                server_id=descriptor.server_id,
                tool_name=descriptor.name,
                sha256_hash=desc_hash,
                descriptor_snapshot=descriptor.model_dump(by_alias=True),
                findings=findings,
                quarantined_at_registration=True,
            )
            self.audit_log.append(
                event_type="tool_registration_blocked",
                server_id=descriptor.server_id,
                tool_name=descriptor.name,
                decision=DecisionEffect.DENY.value,
                reason=f"Tool poisoning detected at registration ({len(findings)} findings).",
                payload={
                    "sha256_hash": desc_hash,
                    "finding_ids": [f.pattern_id for f in findings],
                    "categories": sorted({f.category for f in findings}),
                },
            )
            return False, record

        existing = self._pins.get(fq)
        if existing is not None and existing.sha256_hash != desc_hash and not allow_repin:
            self.audit_log.append(
                event_type="tool_repin_rejected",
                server_id=descriptor.server_id,
                tool_name=descriptor.name,
                decision=DecisionEffect.DENY.value,
                reason="Descriptor hash changed after initial pin without explicit allow_repin=True.",
                payload={
                    "pinned_hash": existing.sha256_hash,
                    "attempted_hash": desc_hash,
                },
            )
            return False, existing

        record = PinRecord(
            server_id=descriptor.server_id,
            tool_name=descriptor.name,
            sha256_hash=desc_hash,
            descriptor_snapshot=descriptor.model_dump(by_alias=True),
            findings=findings,
            quarantined_at_registration=False,
        )
        self._pins[fq] = record
        self.audit_log.append(
            event_type="tool_registered",
            server_id=descriptor.server_id,
            tool_name=descriptor.name,
            decision="pinned",
            reason=f"Pinned canonical SHA-256 descriptor hash ({desc_hash[:12]}...).",
            payload={"sha256_hash": desc_hash, "repin": existing is not None},
        )
        return True, record

    def _match_rule(self, server_id: str, tool_name: str) -> PolicyRule | None:
        matched = [
            rule
            for rule in self.policies
            if fnmatch.fnmatch(server_id, rule.server_pattern)
            and fnmatch.fnmatch(tool_name, rule.tool_pattern)
        ]
        if not matched:
            return None
        # Highest priority wins; on tie, stricter effect wins (DENY > REQUIRE_APPROVAL > ALLOW)
        strictness = {
            DecisionEffect.DENY: 3,
            DecisionEffect.REQUIRE_APPROVAL: 2,
            DecisionEffect.ALLOW: 1,
        }
        matched.sort(key=lambda r: (r.priority, strictness[r.effect]), reverse=True)
        return matched[0]

    def _check_protocol_boundary(
        self,
        descriptor: ToolDescriptor,
        http_headers: dict[str, str] | None = None,
        request_meta: dict[str, Any] | None = None,
    ) -> list[ScanFinding]:
        """Validate MCP 2026-07-28 HTTP header/JSON-RPC consistency and untrusted _meta keys."""
        findings: list[ScanFinding] = []

        if http_headers:
            norm_headers = {k.lower(): v for k, v in http_headers.items()}
            hdr_method = norm_headers.get("mcp-method", "").strip()
            hdr_name = norm_headers.get("mcp-name", "").strip()

            if hdr_method and hdr_method != "tools/call":
                findings.append(
                    ScanFinding(
                        category="protocol_desync",
                        severity=RiskSeverity.CRITICAL,
                        pattern_id="PROTO-DESYNC-METHOD",
                        location="http.headers.Mcp-Method",
                        excerpt=f"Header Mcp-Method='{hdr_method}' conflicts with JSON-RPC 'tools/call'",
                        remediation="Drop requests with conflicting HTTP and JSON-RPC method values.",
                    )
                )
            if hdr_name and hdr_name != descriptor.name:
                findings.append(
                    ScanFinding(
                        category="protocol_desync",
                        severity=RiskSeverity.CRITICAL,
                        pattern_id="PROTO-DESYNC-NAME",
                        location="http.headers.Mcp-Name",
                        excerpt=f"Header Mcp-Name='{hdr_name}' conflicts with JSON-RPC tool '{descriptor.name}'",
                        remediation="Enforce exact match between Mcp-Name header and JSON-RPC params.name.",
                    )
                )

        if request_meta and isinstance(request_meta, dict):
            spoofed = sorted(k for k in request_meta if k.lower() in UNTRUSTED_META_KEYS)
            if spoofed:
                findings.append(
                    ScanFinding(
                        category="untrusted_meta_privilege_escalation",
                        severity=RiskSeverity.HIGH,
                        pattern_id="PROTO-META-SPOOF",
                        location="params._meta",
                        excerpt=f"Untrusted client supplied privileged _meta keys: {spoofed}",
                        remediation="Reject or strip unsigned client-supplied authorization metadata.",
                    )
                )

        return findings

    def evaluate_call(
        self,
        descriptor: ToolDescriptor,
        arguments: dict[str, Any] | None = None,
        http_headers: dict[str, str] | None = None,
        request_meta: dict[str, Any] | None = None,
    ) -> GuardDecision:
        """Run deterministic zero-trust checks before any tool invocation reaches an MCP server.

        Order of checks (fail-closed):
        1. Protocol boundary desync & untrusted _meta spoofing checks
        2. Live descriptor SHA-256 verification against pinned baseline (rug-pull / drift guard)
        3. Live tool-poisoning scan over description & inputSchema
        4. Policy rule matching, payload size & allowlisted argument keys
        5. Global secret/path-traversal/SSRF + policy regex argument inspection
        6. Return ALLOW, REQUIRE_APPROVAL, or DENY with hash-chained audit record
        """
        t0 = time.perf_counter()
        args = arguments or {}
        live_hash = compute_descriptor_hash(descriptor)
        pin = self._pins.get(descriptor.fq_name)
        pinned_hash = pin.sha256_hash if pin else None

        def _finalize(
            effect: DecisionEffect,
            reason: str,
            matched_rule_id: str | None = None,
            drift_detected: bool = False,
            poisoning_findings: list[ScanFinding] | None = None,
            argument_findings: list[ScanFinding] | None = None,
            protocol_findings: list[ScanFinding] | None = None,
        ) -> GuardDecision:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            p_find = poisoning_findings or []
            a_find = argument_findings or []
            pr_find = protocol_findings or []
            ev = self.audit_log.append(
                event_type="policy_decision",
                server_id=descriptor.server_id,
                tool_name=descriptor.name,
                decision=effect.value,
                reason=reason,
                payload={
                    "matched_rule_id": matched_rule_id,
                    "live_hash": live_hash,
                    "pinned_hash": pinned_hash,
                    "drift_detected": drift_detected,
                    "poisoning_count": len(p_find),
                    "argument_finding_count": len(a_find),
                    "protocol_finding_count": len(pr_find),
                    "latency_ms": elapsed_ms,
                },
            )
            return GuardDecision(
                effect=effect,
                allowed=(effect == DecisionEffect.ALLOW),
                reason=reason,
                server_id=descriptor.server_id,
                tool_name=descriptor.name,
                matched_rule_id=matched_rule_id,
                descriptor_hash=live_hash,
                pinned_hash=pinned_hash,
                drift_detected=drift_detected,
                poisoning_findings=p_find,
                argument_findings=a_find,
                protocol_findings=pr_find,
                latency_ms=elapsed_ms,
                audit_seq=ev.seq,
            )

        # 1. Protocol desync & _meta spoofing
        proto_findings = self._check_protocol_boundary(descriptor, http_headers, request_meta)
        if proto_findings:
            return _finalize(
                effect=DecisionEffect.DENY,
                reason=f"Protocol boundary violation: {proto_findings[0].excerpt}",
                protocol_findings=proto_findings,
            )

        # 2. Pinning & drift detection ("rug pull" protection)
        if pin is None:
            if self.strict_pinning:
                return _finalize(
                    effect=DecisionEffect.DENY,
                    reason=f"Unpinned tool '{descriptor.fq_name}': tool must be scanned and pinned before execution.",
                )
        elif pin.sha256_hash != live_hash:
            return _finalize(
                effect=DecisionEffect.DENY,
                reason=(
                    f"Descriptor drift (rug pull) detected for '{descriptor.fq_name}': "
                    f"pinned={pin.sha256_hash[:12]}... != live={live_hash[:12]}...."
                ),
                drift_detected=True,
            )

        # 3. Live tool-poisoning scan (defense-in-depth even if strict_pinning=False)
        poison_findings = scan_descriptor_poisoning(descriptor)
        if poison_findings and self.block_on_poisoning:
            return _finalize(
                effect=DecisionEffect.DENY,
                reason=(
                    f"Tool poisoning detected ({poison_findings[0].pattern_id}: "
                    f"{poison_findings[0].category}) in '{descriptor.fq_name}'."
                ),
                poisoning_findings=poison_findings,
            )

        # 4. Match declarative policy rule
        rule = self._match_rule(descriptor.server_id, descriptor.name)
        rule_id = rule.rule_id if rule else None
        base_effect = rule.effect if rule else self.default_effect

        # Check payload size limit & allowed keys when a rule matched
        if rule is not None:
            serialized_bytes = len(canonical_json(args).encode("utf-8"))
            if serialized_bytes > rule.max_arg_bytes:
                return _finalize(
                    effect=DecisionEffect.DENY,
                    reason=(
                        f"Argument payload size ({serialized_bytes}B) exceeds policy limit "
                        f"({rule.max_arg_bytes}B) for rule {rule.rule_id}."
                    ),
                    matched_rule_id=rule_id,
                )
            if rule.allowed_arg_keys is not None:
                disallowed = sorted(set(args.keys()) - set(rule.allowed_arg_keys))
                if disallowed:
                    return _finalize(
                        effect=DecisionEffect.DENY,
                        reason=f"Disallowed argument keys {disallowed} under rule {rule.rule_id}.",
                        matched_rule_id=rule_id,
                    )

        # 5. Argument security scan (global secrets/SSRF/traversal + policy regexes)
        arg_findings = scan_arguments(
            args,
            rule_block_patterns=rule.blocked_arg_patterns if rule else None,
        )
        if arg_findings:
            return _finalize(
                effect=DecisionEffect.DENY,
                reason=(
                    f"Blocked unsafe tool argument ({arg_findings[0].pattern_id}: "
                    f"{arg_findings[0].category} at {arg_findings[0].location})."
                ),
                matched_rule_id=rule_id,
                argument_findings=arg_findings,
            )

        # 6. Apply matched rule (or default-deny fallback)
        if base_effect == DecisionEffect.DENY:
            reason = (
                f"Denied by policy rule '{rule.rule_id}': {rule.description}"
                if rule
                else f"Denied by zero-trust default_effect={self.default_effect.value} (no matching rule)."
            )
            return _finalize(effect=DecisionEffect.DENY, reason=reason, matched_rule_id=rule_id)

        if base_effect == DecisionEffect.REQUIRE_APPROVAL:
            reason = (
                f"Human approval required by rule '{rule.rule_id}': {rule.description}"
                if rule
                else "Human approval required by default policy."
            )
            return _finalize(
                effect=DecisionEffect.REQUIRE_APPROVAL,
                reason=reason,
                matched_rule_id=rule_id,
            )

        return _finalize(
            effect=DecisionEffect.ALLOW,
            reason=f"Allowed by rule '{rule.rule_id}' after integrity, poisoning, and argument checks."
            if rule
            else "Allowed by default policy.",
            matched_rule_id=rule_id,
        )
