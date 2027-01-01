"""An MCP server that exposes the index as tools.

Why this exists: the retrieval work is useful outside this project's own UI. Exposing it
over the Model Context Protocol means any MCP-aware assistant can search a tenant's
documents and get back passages with their citations, without bespoke integration code
for each client.

The protocol is implemented directly over stdio rather than through an SDK, so the
server adds no dependency and runs anywhere the package runs.
"""

from .server import McpServer, serve_stdio

__all__ = ["McpServer", "serve_stdio"]
