"""The MCP server: protocol conformance, and what the tools return."""

import io
import json

import pytest

from biomed_rag.config import Settings
from biomed_rag.mcp import McpServer, serve_stdio
from biomed_rag.mcp.server import METHOD_NOT_FOUND
from biomed_rag.mcp.tools import build_server


@pytest.fixture(scope="module")
def server():
    return build_server(Settings(answerer="extractive"))


def run(server, requests: list[dict]) -> list[dict]:
    out = io.StringIO()
    serve_stdio(server, stdin=io.StringIO("\n".join(json.dumps(r) for r in requests)), stdout=out)
    return [json.loads(line) for line in out.getvalue().splitlines()]


def call(server, name: str, arguments: dict) -> dict:
    responses = run(
        server,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        ],
    )
    return json.loads(responses[0]["result"]["content"][0]["text"])


def test_initialize_reports_the_protocol_and_server(server):
    result = run(server, [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}])
    body = result[0]["result"]
    assert body["protocolVersion"]
    assert body["serverInfo"]["name"] == "biomed-rag"
    assert "tools" in body["capabilities"]


def test_tools_are_listed_with_schemas(server):
    listed = run(server, [{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}])
    tools = listed[0]["result"]["tools"]
    assert {t["name"] for t in tools} == {"search_literature", "answer_question"}
    for tool in tools:
        assert tool["description"]
        assert tool["inputSchema"]["type"] == "object"
        assert tool["inputSchema"]["required"]


def test_a_notification_is_never_answered(server):
    """Replying to a notification is a protocol violation some clients treat as fatal."""
    responses = run(
        server,
        [
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 7, "method": "tools/list", "params": {}},
        ],
    )
    assert len(responses) == 1
    assert responses[0]["id"] == 7


def test_search_returns_passages_with_their_source(server):
    body = call(server, "search_literature", {"query": "amyloid plaques", "k": 3})
    assert body["passages"]
    for passage in body["passages"]:
        assert passage["source_id"]
        assert passage["text"]


def test_answer_carries_its_sources_and_groundedness(server):
    body = call(
        server,
        "answer_question",
        {"question": "Does clearing plaques from the brain help people think better?", "k": 3},
    )
    assert body["answer"]
    assert body["sources"]
    assert 0.0 <= body["grounded_fraction"] <= 1.0
    # One entry per document, not one per passage: the same paper twice is one source.
    ids = [s["source_id"] for s in body["sources"]]
    assert len(ids) == len(set(ids))


def test_an_unknown_tool_is_an_error_not_a_crash(server):
    responses = run(
        server,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "does_not_exist", "arguments": {}},
            }
        ],
    )
    assert "error" in responses[0]


def test_an_unknown_method_reports_the_right_code(server):
    responses = run(server, [{"jsonrpc": "2.0", "id": 1, "method": "nonsense", "params": {}}])
    assert responses[0]["error"]["code"] == METHOD_NOT_FOUND


def test_a_failing_tool_becomes_an_error_response():
    """One bad tool must not take the server down: the client needs a reply."""
    server = McpServer()

    @server.tool("boom", "always fails", {"type": "object", "properties": {}})
    def boom(arguments: dict) -> dict:  # noqa: ARG001
        raise RuntimeError("inner failure")

    responses = run(
        server,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "boom", "arguments": {}},
            }
        ],
    )
    assert "inner failure" in responses[0]["error"]["message"]


def test_malformed_input_is_skipped_rather_than_fatal(server):
    out = io.StringIO()
    stream = io.StringIO(
        "not json\n\n" + json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/list"}) + "\n"
    )
    serve_stdio(server, stdin=stream, stdout=out)
    responses = [json.loads(line) for line in out.getvalue().splitlines()]
    assert len(responses) == 1
    assert responses[0]["id"] == 4
