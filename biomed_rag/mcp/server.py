"""A minimal stdio MCP server over the retrieval stack.

Implements the three methods a client needs to discover and call tools: initialize,
tools/list and tools/call. Framing is line-delimited JSON-RPC 2.0 on stdin and stdout.

Answers are never invented here. Every tool returns retrieved passages with the
identifier they came from, so the calling assistant can cite what it was given rather
than paraphrasing an unattributed blob.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "biomed-rag"
SERVER_VERSION = "1.0.0"

# JSON-RPC error codes this server uses.
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    handler: Callable[[dict], Any]

    def describe(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.schema,
        }


@dataclass
class McpServer:
    """Routes JSON-RPC requests to registered tools."""

    tools: dict[str, Tool] = field(default_factory=dict)

    def tool(self, name: str, description: str, schema: dict):  # noqa: ANN201
        def register(fn: Callable[[dict], Any]) -> Callable[[dict], Any]:
            self.tools[name] = Tool(name, description, schema, fn)
            return fn

        return register

    def handle(self, request: dict) -> dict | None:
        """One request in, one response out. None means the request was a notification.

        A notification carries no id and must not be answered; replying to one is a
        protocol violation that some clients treat as fatal.
        """
        method = request.get("method")
        request_id = request.get("id")
        if request_id is None:
            return None

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                }
            elif method == "tools/list":
                result = {"tools": [t.describe() for t in self.tools.values()]}
            elif method == "tools/call":
                result = self._call(request.get("params") or {})
            else:
                return _error(request_id, METHOD_NOT_FOUND, f"Unknown method {method!r}")
        except KeyError as exc:
            return _error(request_id, INVALID_PARAMS, str(exc))
        except Exception as exc:  # noqa: BLE001 - a tool failure is a response, not a crash
            return _error(request_id, INTERNAL_ERROR, f"{type(exc).__name__}: {exc}")

        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _call(self, params: dict) -> dict:
        name = params.get("name")
        if name not in self.tools:
            raise KeyError(f"No tool named {name!r}")
        payload = self.tools[name].handler(params.get("arguments") or {})
        # Tool results travel as content blocks. JSON goes in a text block, which every
        # client can render, rather than a custom type only some understand.
        return {
            "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
            "isError": False,
        }


def _error(request_id, code: int, message: str) -> dict:  # noqa: ANN001
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def serve_stdio(server: McpServer, stdin=None, stdout=None) -> None:  # noqa: ANN001
    """Read requests until stdin closes. Malformed lines are skipped, not fatal."""
    source = stdin or sys.stdin
    sink = stdout or sys.stdout
    for line in source:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            continue
        response = server.handle(request)
        if response is not None:
            sink.write(json.dumps(response) + "\n")
            sink.flush()
