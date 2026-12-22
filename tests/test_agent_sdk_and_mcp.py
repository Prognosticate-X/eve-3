"""End-to-end tests for EveToolkit SDK, schema exports, SQLite persistence, and MCP server."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from eve3 import EveToolkit
from eve3.adapters.mcp_server import create_mcp_server


class TestAgentSDKAndMCP(unittest.TestCase):
    def test_schema_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tk = EveToolkit(db_path=Path(tmpdir) / "lib.db")
            specs = tk.get_tool_specs()
            openai_tools = tk.to_openai_tools()
            anthropic_tools = tk.to_anthropic_tools()

            expected_names = {
                "eve3_verify",
                "eve3_distinguish",
                "eve3_synthesize",
                "eve3_crystallize",
                "eve3_recall",
            }
            self.assertEqual({s["name"] for s in specs}, expected_names)
            self.assertEqual({t["function"]["name"] for t in openai_tools}, expected_names)
            self.assertEqual({t["name"] for t in anthropic_tools}, expected_names)

    def test_dispatch_unknown_and_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tk = EveToolkit(db_path=Path(tmpdir) / "lib.db")
            unknown = tk.dispatch("eve3_does_not_exist", {})
            self.assertFalse(unknown["ok"])
            self.assertEqual(unknown["error_type"], "UnknownToolError")

            bad_args = tk.dispatch("eve3_verify", {"examples": []})
            self.assertFalse(bad_args["ok"])
            self.assertEqual(bad_args["error_type"], "ValidationError")

    def test_python_crystallize_and_cross_instance_recall(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "shared.db"
            tk1 = EveToolkit(db_path=db)
            cryst = tk1.dispatch(
                "eve3_crystallize",
                {
                    "programs": [
                        "def safe_head(xs):\n    return xs[0] if xs else None",
                    ],
                    "task_family": "list_safe_access",
                    "domain": "python_pure",
                    "descriptions": ["Return first element or None when list is empty"],
                },
            )
            self.assertTrue(cryst["ok"])
            self.assertEqual(cryst["stored_count"], 1)

            # New toolkit instance reading the same SQLite DB
            tk2 = EveToolkit(db_path=db)
            rec = tk2.dispatch(
                "eve3_recall",
                {"query": "first element empty", "domain": "python_pure", "top_k": 3},
            )
            self.assertTrue(rec["ok"])
            self.assertGreaterEqual(rec["total_found"], 1)
            self.assertEqual(rec["items"][0]["name"], "safe_head")

    def test_dsl_verify_distinguish_synthesize_crystallize(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tk = EveToolkit(db_path=Path(tmpdir) / "dsl.db")
            ver = tk.dispatch(
                "eve3_verify",
                {
                    "code": "(sum x)",
                    "examples": [{"input": [1, 2, 3], "output": 6}],
                    "domain": "dsl",
                },
            )
            self.assertTrue(ver["ok"])
            self.assertTrue(ver["passed"])

            dist = tk.dispatch(
                "eve3_distinguish",
                {
                    "candidates": ["(map (lambda (a) (+ a 1)) x)", "(map (lambda (a) (* a 2)) x)"],
                    "examples": [],
                    "domain": "dsl",
                },
            )
            self.assertEqual(dist["status"], "distinguished")
            self.assertGreater(dist["information_gain"], 0.0)

            syn = tk.dispatch(
                "eve3_synthesize",
                {
                    "examples": [{"input": [1, 2, 3], "output": 6}, {"input": [4, 5], "output": 9}],
                    "domain": "dsl",
                },
            )
            self.assertIn(syn["status"], ("candidate_found", "ambiguous"))
            self.assertIsNotNone(syn["best_program"])

            cryst = tk.dispatch(
                "eve3_crystallize",
                {
                    "programs": [
                        "(map (lambda (a) (+ a 1)) x)",
                        "(map (lambda (a) (+ a 2)) x)",
                    ],
                    "task_family": "list_mapping",
                    "domain": "dsl",
                },
            )
            self.assertTrue(cryst["ok"])

    def test_mcp_server_registers_all_five_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            import asyncio

            mcp = create_mcp_server(db_path=str(Path(tmpdir) / "mcp.db"))
            tools = asyncio.run(mcp.list_tools())
            names = {t.name for t in tools}
            self.assertEqual(
                names,
                {
                    "eve3_verify",
                    "eve3_distinguish",
                    "eve3_synthesize",
                    "eve3_crystallize",
                    "eve3_recall",
                },
            )

            # Call a tool through the MCP server directly
            res = asyncio.run(
                mcp.call_tool(
                    "eve3_verify",
                    {
                        "code": "def inc(x): return x + 1",
                        "examples": [{"input": 2, "output": 3}],
                        "domain": "python_pure",
                    },
                )
            )
            # mcp v2 returns CallToolResult or list[TextContent]
            text = res[0].text if isinstance(res, list) else (res[0][0].text if isinstance(res, tuple) else str(res))
            if hasattr(res, "content") and res.content:
                text = res.content[0].text
            parsed = json.loads(text)
            self.assertTrue(parsed["ok"])
            self.assertTrue(parsed["passed"])

    def test_plugin_manifest_valid_json(self) -> None:
        manifest = Path(__file__).parent.parent / "plugins" / "eve3-verifier" / "plugin.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        allowed_keys = {
            "name",
            "displayName",
            "version",
            "description",
            "logo",
            "suggestedPrompts",
            "author",
            "homepage",
            "repository",
            "disabled",
        }
        self.assertTrue(set(data.keys()).issubset(allowed_keys))
        self.assertEqual(len(data["suggestedPrompts"]), 3)

    def test_quickstart_example_runs(self) -> None:
        script = Path(__file__).parent.parent / "examples" / "agent_sdk_quickstart.py"
        proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        self.assertIn("Distinguish status: distinguished", proc.stdout)


if __name__ == "__main__":
    unittest.main()

