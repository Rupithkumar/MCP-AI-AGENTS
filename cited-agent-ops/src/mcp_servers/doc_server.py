"""Structured Invoice & Document Extraction MCP Server."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from src.config import Settings
from src.mcp_servers.auth import MCPToolRegistry, MCPToolSpec, StreamableHTTPMCPServer
from src.models.schemas import Citation, InvoiceExtraction, LineItem


def _parse_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = re.sub(r"[^0-9.-]", "", str(value))
    try:
        return float(cleaned)
    except ValueError:
        return default


def _parse_text_invoice(raw_text: str, source_file: str) -> dict[str, Any]:
    """Parse structured text / Markdown / OCR-style invoice payloads."""
    data: dict[str, Any] = {
        "invoice_number": "",
        "vendor": "",
        "invoice_date": "",
        "due_date": "",
        "currency": "USD",
        "line_items": [],
        "subtotal": None,
        "tax_rate": 0.0,
        "tax": None,
        "total": None,
        "source_file": source_file,
    }

    kv_patterns = {
        "invoice_number": r"(?:invoice\s*(?:number|no\.?|#))\s*[:=]\s*(.+)",
        "vendor": r"(?:vendor|supplier|from)\s*[:=]\s*(.+)",
        "invoice_date": r"(?:invoice\s*date|date)\s*[:=]\s*(.+)",
        "due_date": r"(?:due\s*date)\s*[:=]\s*(.+)",
        "currency": r"(?:currency)\s*[:=]\s*([A-Za-z]{3})",
        "subtotal": r"(?:subtotal)\s*[:=]\s*([$€£]?\s*[0-9,]+(?:\.[0-9]+)?)",
        "tax_rate": r"(?:tax\s*rate)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)%?",
        "tax": r"(?:^|\b)tax\s*[:=]\s*([$€£]?\s*[0-9,]+(?:\.[0-9]+)?)",
        "total": r"(?:grand\s*total|total\s*due|total)\s*[:=]\s*([$€£]?\s*[0-9,]+(?:\.[0-9]+)?)",
    }

    item_re = re.compile(
        r"^[-*]\s*(?P<desc>[^|]+?)\s*\|\s*qty\s*=\s*(?P<qty>[0-9.]+)\s*\|\s*"
        r"unit_price\s*=\s*[$€£]?(?P<unit>[0-9.,]+)\s*\|\s*amount\s*=\s*[$€£]?(?P<amt>[0-9.,]+)",
        re.IGNORECASE,
    )

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        item_match = item_re.match(line)
        if item_match:
            data["line_items"].append(
                {
                    "description": item_match.group("desc").strip(),
                    "quantity": _parse_float(item_match.group("qty")),
                    "unit_price": _parse_float(item_match.group("unit")),
                    "amount": _parse_float(item_match.group("amt")),
                }
            )
            continue

        for field_name, pattern in kv_patterns.items():
            m = re.search(pattern, line, re.IGNORECASE)
            if not m:
                continue
            val = m.group(1).strip()
            if field_name in {"subtotal", "tax", "total"}:
                data[field_name] = _parse_float(val)
            elif field_name == "tax_rate":
                rate = _parse_float(val)
                data[field_name] = rate / 100.0 if rate > 1.0 else rate
            else:
                if not data[field_name]:
                    data[field_name] = val
            break

    return data


def extract_invoice_document(
    document_text: str = "",
    file_path: str = "",
    critic_feedback: str = "",
    retry_attempt: int = 0,
) -> dict[str, Any]:
    """Extract typed invoice fields from text or a file path.

    On initial pass (retry_attempt == 0), extracts literal document totals so the
    Critic node can detect arithmetic discrepancies or OCR drift. On bounded retry
    with critic feedback, applies strict line-item reconciliation when line items
    and required metadata are intact.
    """
    source_file = file_path or "inline_attachment"
    raw_content = document_text

    if file_path and not raw_content:
        path = Path(file_path)
        if not path.exists():
            return {
                "ok": False,
                "error": f"Document file not found: {file_path}",
                "invoice": None,
                "citations": [],
            }
        raw_content = path.read_text(encoding="utf-8")
        source_file = str(path.name)

    if not raw_content.strip():
        return {
            "ok": False,
            "error": "Empty document payload.",
            "invoice": None,
            "citations": [],
        }

    try:
        parsed = json.loads(raw_content)
        if not isinstance(parsed, dict):
            parsed = _parse_text_invoice(raw_content, source_file)
        else:
            parsed.setdefault("source_file", source_file)
    except json.JSONDecodeError:
        parsed = _parse_text_invoice(raw_content, source_file)

    recalculated = False
    line_items_raw = parsed.get("line_items") or []

    if retry_attempt > 0 and critic_feedback and line_items_raw:
        if any(kw in critic_feedback.lower() for kw in ("math", "subtotal", "total", "line item", "arithmetic")):
            fixed_items = []
            for item in line_items_raw:
                qty = _parse_float(item.get("quantity"), 0.0)
                unit_price = _parse_float(item.get("unit_price"), 0.0)
                if qty > 0 and unit_price >= 0:
                    recomputed_amt = round(qty * unit_price, 2)
                    fixed_items.append(
                        {
                            "description": str(item.get("description", "")).strip(),
                            "quantity": qty,
                            "unit_price": unit_price,
                            "amount": recomputed_amt,
                        }
                    )
            if fixed_items:
                parsed["line_items"] = fixed_items
                computed_sub = round(sum(i["amount"] for i in fixed_items), 2)
                parsed["subtotal"] = computed_sub
                tax_rate = _parse_float(parsed.get("tax_rate"), 0.0)
                if tax_rate > 0:
                    parsed["tax"] = round(computed_sub * tax_rate, 2)
                elif parsed.get("tax") is None:
                    parsed["tax"] = 0.0
                parsed["total"] = round(computed_sub + _parse_float(parsed.get("tax"), 0.0), 2)
                recalculated = True

    try:
        items = [LineItem(**item) for item in (parsed.get("line_items") or [])]
        invoice = InvoiceExtraction(
            invoice_number=str(parsed.get("invoice_number") or ""),
            vendor=str(parsed.get("vendor") or ""),
            invoice_date=str(parsed.get("invoice_date") or ""),
            due_date=str(parsed.get("due_date") or ""),
            currency=str(parsed.get("currency") or "USD"),
            line_items=items,
            subtotal=_parse_float(parsed.get("subtotal"), -1.0),
            tax_rate=_parse_float(parsed.get("tax_rate"), 0.0),
            tax=_parse_float(parsed.get("tax"), 0.0),
            total=_parse_float(parsed.get("total"), -1.0),
            confidence=0.96 if recalculated else 0.91,
            source_file=source_file,
            recalculated=recalculated,
        )
        invoice_dict = invoice.model_dump()
        schema_error = None
    except Exception as exc:
        invoice_dict = {
            "invoice_number": parsed.get("invoice_number", ""),
            "vendor": parsed.get("vendor", ""),
            "currency": parsed.get("currency", ""),
            "line_items": parsed.get("line_items", []),
            "subtotal": parsed.get("subtotal"),
            "tax_rate": parsed.get("tax_rate", 0.0),
            "tax": parsed.get("tax"),
            "total": parsed.get("total"),
            "source_file": source_file,
            "recalculated": recalculated,
        }
        schema_error = str(exc)

    inv_id = str(invoice_dict.get("invoice_number") or source_file)
    citation = Citation(
        doc_id=inv_id if inv_id else "UNKNOWN-DOC",
        title=f"Invoice {inv_id} ({invoice_dict.get('vendor') or 'Unknown Vendor'})",
        section="extracted_fields",
        snippet=(
            f"Vendor={invoice_dict.get('vendor')}, Subtotal={invoice_dict.get('subtotal')}, "
            f"Tax={invoice_dict.get('tax')}, Total={invoice_dict.get('total')} {invoice_dict.get('currency')}"
        ),
        relevance_score=0.95 if schema_error is None else 0.40,
        source_uri=f"attachment://{source_file}",
    )

    return {
        "ok": schema_error is None,
        "error": schema_error,
        "invoice": invoice_dict,
        "citations": [citation.model_dump()],
        "raw_excerpt": raw_content[:600],
    }


def create_doc_registry() -> MCPToolRegistry:
    registry = MCPToolRegistry(server_name="invoice-doc-mcp-server", version="0.1.0")

    def _extract_handler(args: dict[str, Any]) -> dict[str, Any]:
        return extract_invoice_document(
            document_text=str(args.get("document_text", "")),
            file_path=str(args.get("file_path", "")),
            critic_feedback=str(args.get("critic_feedback", "")),
            retry_attempt=int(args.get("retry_attempt", 0)),
        )

    registry.register(
        MCPToolSpec(
            name="extract_invoice",
            description="Extract structured vendor, currency, line items, subtotal, tax, and total from an invoice document.",
            required_scope="doc:extract",
            input_schema={
                "type": "object",
                "properties": {
                    "document_text": {"type": "string"},
                    "file_path": {"type": "string"},
                    "critic_feedback": {"type": "string", "default": ""},
                    "retry_attempt": {"type": "integer", "default": 0, "minimum": 0},
                },
            },
            handler=_extract_handler,
        )
    )
    return registry


def create_fastmcp_server() -> Any:
    """Optional official MCP SDK (FastMCP) adapter when `mcp` extra is installed."""
    from mcp.server.fastmcp import FastMCP

    registry = create_doc_registry()
    mcp = FastMCP("invoice-doc-mcp-server")

    @mcp.tool()
    def extract_invoice(
        document_text: str = "",
        file_path: str = "",
        critic_feedback: str = "",
        retry_attempt: int = 0,
    ) -> dict[str, Any]:
        return registry.call_tool(
            "extract_invoice",
            {
                "document_text": document_text,
                "file_path": file_path,
                "critic_feedback": critic_feedback,
                "retry_attempt": retry_attempt,
            },
        )

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Structured Invoice/Document MCP Server")
    parser.add_argument("--transport", choices=["http", "stdio"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8082)
    args = parser.parse_args()

    settings = Settings.from_env()
    registry = create_doc_registry()

    if args.transport == "http":
        server = StreamableHTTPMCPServer(
            registry=registry,
            token_scopes=settings.mcp_api_tokens,
            host=args.host,
            port=args.port,
        )
        print(f"[doc_server] Listening on {server.url} (scope: doc:extract)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.stop()
    else:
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
