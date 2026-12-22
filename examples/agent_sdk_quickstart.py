"""Minimal quickstart showing how any custom Python Agent integrates EveToolkit."""

from pathlib import Path
import tempfile

from eve3 import EveToolkit


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        toolkit = EveToolkit(db_path=Path(tmpdir) / "agent_library.db")

        # 1. Export schemas for OpenAI / Gemini / Anthropic function calling
        openai_tools = toolkit.to_openai_tools()
        anthropic_tools = toolkit.to_anthropic_tools()
        print(f"Exported {len(openai_tools)} OpenAI tools & {len(anthropic_tools)} Anthropic tools.")

        # 2. Disambiguate two subtly different candidate implementations
        cand_a = "def agg(xs):\n    return max(xs) if xs else 0"
        cand_b = "def agg(xs):\n    return max([x for x in xs if x > 0], default=0)"
        dist = toolkit.dispatch(
            "eve3_distinguish",
            {
                "candidates": [cand_a, cand_b],
                "examples": [{"input": [5], "output": 5}, {"input": [2, 8], "output": 8}],
                "domain": "python_pure",
            },
        )
        print("Distinguish status:", dist["status"])
        print("Best probe input:", dist["best_probe_input"])
        print("Outputs:", dist["candidate_outputs"])
        print("Summary:", dist["summary"])

        # 3. Verify the chosen candidate safely in a subprocess sandbox
        verify = toolkit.dispatch(
            "eve3_verify",
            {
                "code": cand_a,
                "examples": [
                    {"input": [], "output": 0},
                    {"input": [-5, -2], "output": -2},
                ],
                "domain": "python_pure",
            },
        )
        print("Verify passed:", verify["passed"], f"({verify['passed_count']}/{verify['total_count']})")

        # 4. Crystallize the verified helper and recall it later
        cryst = toolkit.dispatch(
            "eve3_crystallize",
            {
                "programs": [cand_a],
                "task_family": "list_aggregation",
                "domain": "python_pure",
                "descriptions": ["Safe max over integer list returning 0 for empty input"],
            },
        )
        print("Crystallized count:", cryst["stored_count"])

        recalled = toolkit.dispatch(
            "eve3_recall",
            {"query": "max empty list", "domain": "python_pure", "top_k": 3},
        )
        print("Recalled:", [(it["name"], it["score"]) for it in recalled["items"]])


if __name__ == "__main__":
    main()
