"""Bearer token / scope validation middleware and Streamable HTTP MCP transport."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable


class MCPAuthError(PermissionError):
    """Raised when a bearer token is missing, invalid, or lacks required scopes."""

    def __init__(self, message: str, status_code: int = 401) -> None:
        super().__init__(message)
        self.status_code = status_code


class BearerScopeValidator:
    """Validates HTTP Authorization bearer tokens against required MCP tool scopes."""

    def __init__(self, token_scopes: dict[str, list[str]]) -> None:
        self._token_scopes = {
            token: set(scopes) for token, scopes in token_scopes.items()
        }

    def validate(self, auth_header: str | None, required_scope: str) -> set[str]:
        if not auth_header or not auth_header.startswith("Bearer "):
            raise MCPAuthError("Missing or malformed Bearer token.", status_code=401)
        token = auth_header.removeprefix("Bearer ").strip()
        scopes = self._token_scopes.get(token)
        if scopes is None:
            raise MCPAuthError("Invalid bearer token.", status_code=401)
        if required_scope and required_scope not in scopes:
            raise MCPAuthError(
                f"Insufficient scope: required '{required_scope}', granted {sorted(scopes)}.",
                status_code=403,
            )
        return scopes


@dataclass
class MCPToolSpec:
    """Registered MCP tool descriptor with required authorization scope."""

    name: str
    description: str
    required_scope: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]]


class MCPToolRegistry:
    """JSON-RPC 2.0 MCP server core supporting initialize, tools/list, and tools/call."""

    def __init__(self, server_name: str, version: str = "0.1.0") -> None:
        self.server_name = server_name
        self.version = version
        self._tools: dict[str, MCPToolSpec] = {}

    def register(self, spec: MCPToolSpec) -> None:
        self._tools[spec.name] = spec

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "inputSchema": t.input_schema,
                "annotations": {"requiredScope": t.required_scope},
            }
            for t in self._tools.values()
        ]

    def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        validator: BearerScopeValidator | None = None,
        auth_header: str | None = None,
    ) -> dict[str, Any]:
        spec = self._tools.get(tool_name)
        if spec is None:
            raise KeyError(f"Unknown MCP tool: {tool_name}")
        if validator is not None:
            validator.validate(auth_header, spec.required_scope)
        return spec.handler(arguments)

    def handle_jsonrpc(
        self,
        payload: dict[str, Any],
        validator: BearerScopeValidator | None = None,
        auth_header: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        req_id = payload.get("id")
        method = payload.get("method")
        params = payload.get("params") or {}

        if method == "initialize":
            if validator is not None:
                validator.validate(auth_header, required_scope="")
            return 200, {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2025-03-26",
                    "serverInfo": {"name": self.server_name, "version": self.version},
                    "capabilities": {"tools": {"listChanged": False}},
                },
            }

        if method == "tools/list":
            if validator is not None:
                validator.validate(auth_header, required_scope="")
            return 200, {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.list_tools()},
            }

        if method == "tools/call":
            tool_name = params.get("name", "")
            arguments = params.get("arguments") or {}
            try:
                result = self.call_tool(
                    tool_name=tool_name,
                    arguments=arguments,
                    validator=validator,
                    auth_header=auth_header,
                )
                return 200, {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result)}],
                        "structuredContent": result,
                        "isError": False,
                    },
                }
            except MCPAuthError as exc:
                return exc.status_code, {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32001, "message": str(exc)},
                }
            except KeyError as exc:
                return 404, {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": str(exc)},
                }
            except Exception as exc:
                return 400, {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32603, "message": str(exc)},
                }

        return 400, {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Unsupported MCP method: {method}"},
        }


class StreamableHTTPMCPServer:
    """Streamable HTTP MCP server exposing POST /mcp and GET /health with bearer/scope auth."""

    def __init__(
        self,
        registry: MCPToolRegistry,
        token_scopes: dict[str, list[str]],
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.registry = registry
        self.validator = BearerScopeValidator(token_scopes)
        self.host = host
        self._server = ThreadingHTTPServer((host, port), self._make_handler())
        self.port = self._server.server_address[1]
        self._thread: threading.Thread | None = None

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        registry = self.registry
        validator = self.validator

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                if self.path in ("/", "/health"):
                    body = json.dumps(
                        {
                            "status": "ok",
                            "server": registry.server_name,
                            "mcp_endpoint": "POST /mcp",
                            "tools": [t["name"] for t in registry.list_tools()],
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/mcp":
                    body = json.dumps(
                        {
                            "error": "Method Not Allowed",
                            "detail": "Streamable HTTP MCP endpoint requires HTTP POST with JSON-RPC 2.0 body and Bearer Authorization header.",
                        }
                    ).encode("utf-8")
                    self.send_response(405)
                    self.send_header("Allow", "POST")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_error(404, "Not Found")

            def do_POST(self) -> None:
                if self.path != "/mcp":
                    self.send_error(404, "Not Found")
                    return
                content_length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_length)
                try:
                    payload = json.loads(raw_body.decode("utf-8"))
                except json.JSONDecodeError:
                    err = json.dumps(
                        {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
                    ).encode()
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                auth_header = self.headers.get("Authorization")
                try:
                    status, response_obj = registry.handle_jsonrpc(
                        payload=payload,
                        validator=validator,
                        auth_header=auth_header,
                    )
                except MCPAuthError as exc:
                    status = exc.status_code
                    response_obj = {
                        "jsonrpc": "2.0",
                        "id": payload.get("id"),
                        "error": {"code": -32001, "message": str(exc)},
                    }

                accept = self.headers.get("Accept", "application/json")
                if "text/event-stream" in accept and status == 200:
                    sse_body = f"event: message\ndata: {json.dumps(response_obj)}\n\n".encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Length", str(len(sse_body)))
                    self.end_headers()
                    self.wfile.write(sse_body)
                    return

                body = json.dumps(response_obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return Handler

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/mcp"

    def start_background(self) -> None:
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def serve_forever(self) -> None:
        self._server.serve_forever()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


class StreamableHTTPMCPClient:
    """Lightweight Streamable HTTP MCP client supporting bearer token auth."""

    def __init__(self, endpoint_url: str, bearer_token: str | None = None, timeout: float = 5.0) -> None:
        self.endpoint_url = endpoint_url
        self.bearer_token = bearer_token
        self.timeout = timeout
        self._req_counter = 0

    def _post(self, method: str, params: dict[str, Any] | None = None, sse: bool = False) -> tuple[int, dict[str, Any]]:
        self._req_counter += 1
        payload = {"jsonrpc": "2.0", "id": self._req_counter, "method": method, "params": params or {}}
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if sse else "application/json",
        }
        if self.bearer_token:
            headers["Authorization"] = f"Bearer {self.bearer_token}"

        req = urllib.request.Request(
            self.endpoint_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                if resp.headers.get("Content-Type", "").startswith("text/event-stream"):
                    for line in raw.splitlines():
                        if line.startswith("data: "):
                            return resp.status, json.loads(line.removeprefix("data: "))
                return resp.status, json.loads(raw)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8")
            try:
                return exc.code, json.loads(body)
            except json.JSONDecodeError:
                return exc.code, {"error": {"message": body}}

    def list_tools(self) -> tuple[int, dict[str, Any]]:
        return self._post("tools/list")

    def call_tool(self, name: str, arguments: dict[str, Any], sse: bool = False) -> tuple[int, dict[str, Any]]:
        return self._post("tools/call", {"name": name, "arguments": arguments}, sse=sse)
