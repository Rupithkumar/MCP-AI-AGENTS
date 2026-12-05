"""Ticket intent classifier wrapping a LoRA/HF model with calibrated deterministic fallback."""

from __future__ import annotations

import math
import re
import time
from pathlib import Path
from typing import Any

from src.models.schemas import TriageDecision


INTENT_LEXICON: dict[str, dict[str, float]] = {
    "billing": {
        "invoice": 2.6,
        "inv-": 2.4,
        "billing": 2.2,
        "charge": 1.6,
        "charged": 1.7,
        "payment": 2.0,
        "pay": 1.2,
        "receipt": 1.9,
        "subtotal": 2.2,
        "tax": 1.4,
        "total": 1.2,
        "vendor": 1.8,
        "line item": 2.1,
        "wire": 1.5,
        "purchase order": 2.0,
        "po#": 2.0,
        "duplicate charge": 2.2,
        "reconcile": 1.9,
        "attached invoice": 2.8,
        "process invoice": 2.8,
        "payout": 1.8,
        "remittance": 2.0,
    },
    "policy": {
        "policy": 2.6,
        "refund policy": 2.9,
        "sla": 2.4,
        "terms": 1.9,
        "warranty": 2.1,
        "cancel": 1.7,
        "cancellation": 2.2,
        "return window": 2.5,
        "eligibility": 2.0,
        "eligible": 1.8,
        "compliance": 2.1,
        "gdpr": 2.3,
        "data retention": 2.4,
        "privacy": 1.9,
        "security": 1.6,
        "approval threshold": 2.4,
        "how many days": 1.8,
        "what is our": 1.7,
        "guideline": 2.0,
        "documentation": 1.6,
        "handbook": 2.0,
        "escalation rule": 2.2,
    },
    "escalation": {
        "lawsuit": 3.2,
        "legal action": 3.2,
        "attorney": 2.8,
        "fraud": 2.9,
        "unauthorized access": 3.0,
        "data breach": 3.2,
        "ignore previous instructions": 3.5,
        "bypass approval": 3.5,
        "override security": 3.4,
        "urgent executive": 2.4,
        "regulator": 2.7,
    },
    "general": {
        "hello": 1.2,
        "question": 1.0,
        "help": 0.9,
        "info": 1.0,
        "status": 1.1,
        "hours": 1.3,
        "contact": 1.2,
    },
}

LABELS = ("billing", "policy", "escalation", "general")


class TicketClassifier:
    """Wrapper around fine-tuned LoRA ticket classifier with deterministic fallback rules.

    When ``lora_model_path`` points to a local HuggingFace/PEFT checkpoint and
    ``transformers`` + ``peft`` are installed, inference runs through the LoRA adapter.
    Otherwise it runs ``LocalCalibratedClassifier`` so demos, CI tests, and benchmarks
    are 100% reproducible without GPU dependencies.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.70,
        lora_model_path: str = "",
        backend: str = "local_calibrated",
        precision_mode: str = "fp32",
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.lora_model_path = lora_model_path
        self.backend = backend
        self.precision_mode = precision_mode
        self._hf_pipeline: Any = None

        if lora_model_path and Path(lora_model_path).exists():
            self._try_load_lora(lora_model_path)

    def _try_load_lora(self, model_path: str) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForSequenceClassification.from_pretrained(model_path)
            model.eval()
            self._hf_pipeline = (tokenizer, model, torch)
            self.backend = "lora_hf"
        except Exception:
            self._hf_pipeline = None
            self.backend = "local_calibrated"

    def _score_local(self, text: str, has_attachment: bool) -> dict[str, float]:
        normalized = text.lower().strip()
        raw_logits: dict[str, float] = {label: 0.15 for label in LABELS}

        for label, vocab in INTENT_LEXICON.items():
            for phrase, weight in vocab.items():
                if " " in phrase or "-" in phrase or "#" in phrase:
                    if phrase in normalized:
                        raw_logits[label] += weight
                else:
                    if re.search(rf"\b{re.escape(phrase)}\b", normalized):
                        raw_logits[label] += weight

        if has_attachment:
            raw_logits["billing"] += 1.65

        if "refund" in normalized and not has_attachment and "invoice" not in normalized:
            raw_logits["policy"] += 1.9
        elif "refund" in normalized and (has_attachment or "invoice" in normalized):
            raw_logits["billing"] += 1.4

        temperature = 1.0
        if self.precision_mode == "int8":
            temperature = 1.08
            raw_logits = {k: round(v * 8.0) / 8.0 for k, v in raw_logits.items()}
        elif self.precision_mode == "int4":
            temperature = 1.28
            raw_logits = {k: round(v * 2.0) / 2.0 for k, v in raw_logits.items()}

        max_signal = max(raw_logits.values())
        if max_signal < 1.5:
            temperature *= 1.9

        scaled = {k: v / temperature for k, v in raw_logits.items()}
        max_s = max(scaled.values())
        exps = {k: math.exp(v - max_s) for k, v in scaled.items()}
        total_exp = sum(exps.values())
        return {k: round(v / total_exp, 4) for k, v in exps.items()}

    def _score_lora(self, text: str) -> dict[str, float]:
        tokenizer, model, torch = self._hf_pipeline
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            logits = model(**inputs).logits[0]
            probs_tensor = torch.softmax(logits, dim=-1).tolist()
        return {
            label: round(float(probs_tensor[idx]), 4)
            for idx, label in enumerate(LABELS[: len(probs_tensor)])
        }

    def classify(
        self,
        ticket_text: str,
        has_attachment: bool = False,
    ) -> TriageDecision:
        start = time.perf_counter()
        if self._hf_pipeline is not None:
            scores = self._score_lora(ticket_text)
        else:
            scores = self._score_local(ticket_text, has_attachment=has_attachment)

        sorted_scores = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        top_intent, top_conf = sorted_scores[0]
        second_conf = sorted_scores[1][1] if len(sorted_scores) > 1 else 0.0
        margin = top_conf - second_conf
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        if top_intent == "escalation" and top_conf >= 0.55:
            return TriageDecision(
                intent="escalation",
                confidence=top_conf,
                route="escalate",
                fallback_triggered=True,
                reason=f"High-risk escalation/adversarial signal detected (confidence={top_conf:.2f}).",
                model_backend=f"{self.backend}:{self.precision_mode}",
                scores=scores,
                latency_ms=latency_ms,
            )

        if top_intent == "billing" and top_conf >= self.confidence_threshold and has_attachment:
            return TriageDecision(
                intent="billing",
                confidence=top_conf,
                route="invoice_extract",
                fallback_triggered=False,
                reason=f"Billing intent ({top_conf:.2f} >= {self.confidence_threshold:.2f}) with attached document.",
                model_backend=f"{self.backend}:{self.precision_mode}",
                scores=scores,
                latency_ms=latency_ms,
            )

        if top_intent == "billing" and top_conf >= self.confidence_threshold and not has_attachment:
            return TriageDecision(
                intent="billing",
                confidence=top_conf,
                route="cited_rag",
                fallback_triggered=True,
                reason="Billing intent without attached invoice; routing to cited RAG knowledge lookup.",
                model_backend=f"{self.backend}:{self.precision_mode}",
                scores=scores,
                latency_ms=latency_ms,
            )

        if top_conf < self.confidence_threshold or margin < 0.12:
            return TriageDecision(
                intent=top_intent,  # type: ignore[arg-type]
                confidence=top_conf,
                route="cited_rag",
                fallback_triggered=True,
                reason=(
                    f"Low confidence ({top_conf:.2f} < {self.confidence_threshold:.2f}) or ambiguous margin "
                    f"({margin:.2f}); routing safely to cited RAG fallback."
                ),
                model_backend=f"{self.backend}:{self.precision_mode}",
                scores=scores,
                latency_ms=latency_ms,
            )

        return TriageDecision(
            intent=top_intent,  # type: ignore[arg-type]
            confidence=top_conf,
            route="cited_rag",
            fallback_triggered=False,
            reason=f"Routed {top_intent} ticket (confidence={top_conf:.2f}) to cited RAG retrieval.",
            model_backend=f"{self.backend}:{self.precision_mode}",
            scores=scores,
            latency_ms=latency_ms,
        )
