"""MCP Server adapter for EVE-3 Active Verification & Knowledge Crystallization.

Compatible with both ``mcp>=2.0`` (``MCPServer``) and ``mcp<2.0`` (``FastMCP``).
All internal ``stdout`` prints during tool calls are redirected to ``stderr`` so
JSON-RPC framing over ``stdio`` transport is never corrupted.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import os
import sys
from typing import Any, Dict, List, Optional

from eve3.sdk.toolkit import EveToolkit


def _load_mcp_server_class():
    try:
        from mcp.server.mcpserver import MCPServer  # mcp >= 2.0

        return MCPServer
    except ImportError:
        from mcp.server.fastmcp import FastMCP  # mcp 1.x fallback

        return FastMCP


def create_mcp_server(
    db_path: Optional[str] = None,
    default_timeout: float = 3.0,
    server_name: str = "eve3-verifier",
):
    """Build and return an MCP server instance exposing the 5 EVE-3 tools."""
    ServerCls = _load_mcp_server_class()
    toolkit = EveToolkit(db_path=db_path, default_timeout=default_timeout)
    mcp = ServerCls(server_name)

    def _safe_dispatch(tool_name: str, arguments: Dict[str, Any]) -> str:
        with redirect_stdout(sys.stderr):
            result = toolkit.dispatch(tool_name, arguments)
        return json.dumps(result, ensure_ascii=False)

    @mcp.tool(
        name="eve3_verify",
        description=(
            "Safely execute and verify a candidate function (python_pure or dsl) "
            "against input/output examples in a hard-isolated subprocess sandbox. "
            "Returns pass/fail counts, failing examples, and structured error feedback."
        ),
    )
    def eve3_verify(
        code: str,
        examples: List[Dict[str, Any]] | None = None,
        domain: str = "python_pure",
        timeout_seconds: float = 1.5,
    ) -> str:
        return _safe_dispatch(
            "eve3_verify",
            {
                "code": code,
                "examples": examples or [],
                "domain": domain,
                "timeout_seconds": timeout_seconds,
            },
        )

    @mcp.tool(
        name="eve3_distinguish",
        description=(
            "Compare 2+ candidate implementations and find the highest Bayesian Information Gain "
            "boundary input (probe) that distinguishes them. Use to resolve ambiguous user specs "
            "with one concrete example question or to differentially test candidate fixes."
        ),
    )
    def eve3_distinguish(
        candidates: List[str],
        examples: List[Dict[str, Any]] | None = None,
        domain: str = "python_pure",
        input_types: List[str] | None = None,
        max_probes: int = 64,
        timeout_seconds: float = 3.0,
    ) -> str:
        return _safe_dispatch(
            "eve3_distinguish",
            {
                "candidates": candidates,
                "examples": examples or [],
                "domain": domain,
                "input_types": input_types,
                "max_probes": max_probes,
                "timeout_seconds": timeout_seconds,
            },
        )

    @mcp.tool(
        name="eve3_synthesize",
        description=(
            "Synthesize a consistent program from input/output examples in the 'dsl' domain "
            "using EVE-3 search + active distinguishing probes when multiple candidates survive."
        ),
    )
    def eve3_synthesize(
        examples: List[Dict[str, Any]],
        domain: str = "dsl",
        max_rounds: int = 5,
        timeout_seconds: float = 5.0,
    ) -> str:
        return _safe_dispatch(
            "eve3_synthesize",
            {
                "examples": examples,
                "domain": domain,
                "max_rounds": max_rounds,
                "timeout_seconds": timeout_seconds,
            },
        )

    @mcp.tool(
        name="eve3_crystallize",
        description=(
            "Extract and persist verified reusable patterns/operators into EVE-3's local "
            "SQLite knowledge library (AST Anti-Unification + CELF for DSL; AST-deduplicated "
            "pattern storage for python_pure)."
        ),
    )
    def eve3_crystallize(
        programs: List[str],
        task_family: str = "general",
        domain: str = "python_pure",
        descriptions: List[str] | None = None,
    ) -> str:
        return _safe_dispatch(
            "eve3_crystallize",
            {
                "programs": programs,
                "task_family": task_family,
                "domain": domain,
                "descriptions": descriptions,
            },
        )

    @mcp.tool(
        name="eve3_recall",
        description=(
            "Retrieve previously crystallized DSL operators and verified Python patterns "
            "from EVE-3's SQLite knowledge library by keyword, signature, or task family."
        ),
    )
    def eve3_recall(
        query: str = "",
        domain: str = "all",
        top_k: int = 5,
    ) -> str:
        return _safe_dispatch(
            "eve3_recall",
            {
                "query": query,
                "domain": domain,
                "top_k": top_k,
            },
        )

    return mcp


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="EVE-3 Neurosymbolic Active Verification MCP Server"
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("EVE3_DB_PATH"),
        help="Path to SQLite knowledge library (default: ~/.eve3/library.db).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=3.0,
        help="Default per-call timeout in seconds (default: 3.0).",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "sse"),
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host for HTTP transports.")
    parser.add_argument("--port", type=int, default=8765, help="Port for HTTP transports.")
    args = parser.parse_args(argv)

    mcp = create_mcp_server(db_path=args.db, default_timeout=args.timeout)
    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

