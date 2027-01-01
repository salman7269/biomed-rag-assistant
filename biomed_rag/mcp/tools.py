"""The tools the MCP server exposes over an index."""

from __future__ import annotations

from ..assistant import Assistant
from ..config import Settings
from .server import McpServer

SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "What to look for, in plain language."},
        "k": {
            "type": "integer",
            "minimum": 1,
            "maximum": 10,
            "default": 5,
            "description": "How many passages to return.",
        },
    },
    "required": ["query"],
}

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string", "description": "The question to answer."},
        "k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
    },
    "required": ["question"],
}


def build_server(settings: Settings | None = None) -> McpServer:
    """An MCP server over the index the settings point at."""
    assistant = Assistant(settings or Settings())
    server = McpServer()

    @server.tool(
        "search_literature",
        "Search the indexed documents and return matching passages with their source "
        "identifiers. Use this to gather evidence before answering; every passage "
        "carries the identifier it came from so it can be cited.",
        SEARCH_SCHEMA,
    )
    def search(arguments: dict) -> dict:
        k = int(arguments.get("k", 5))
        hits = assistant.retriever.search(
            arguments["query"], k, assistant.settings.max_per_document
        )
        return {
            "query": arguments["query"],
            "passages": [
                {
                    "id": h.passage.passage_id,
                    "source_id": h.pmid,
                    "title": h.passage.title,
                    "section": h.passage.section,
                    "text": h.passage.text,
                    "score": h.score,
                }
                for h in hits
            ],
        }

    @server.tool(
        "answer_question",
        "Answer a question from the indexed documents. Returns the answer with a "
        "citation on every sentence, the passages it was drawn from, and the share of "
        "sentences that are grounded in those passages.",
        ANSWER_SCHEMA,
    )
    def answer(arguments: dict) -> dict:
        result = assistant.ask(arguments["question"], k=int(arguments.get("k", 5)))
        written, score = result.answer, result.score
        # One entry per source document, in the order they were first cited.
        seen: dict[str, dict] = {}
        for hit in written.hits:
            seen.setdefault(
                hit.pmid,
                {
                    "source_id": hit.pmid,
                    "title": hit.passage.title,
                    "section": hit.passage.section,
                },
            )
        return {
            "question": arguments["question"],
            "answer": written.text,
            "answerer": written.answerer,
            "sentences": score.sentences,
            "grounded_fraction": score.groundedness,
            "citation_rate": score.citation_rate,
            "sources": list(seen.values()),
        }

    return server
