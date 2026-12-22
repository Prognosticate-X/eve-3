"""Tests for the python_pure domain verifier and Bayesian distinguishing prober."""

import unittest

from eve3.domains.python_pure import (
    distinguish_python_candidates,
    extract_function_signature,
    verify_python_candidate,
)


class TestPythonPureDomain(unittest.TestCase):
    def test_extract_function_signature(self) -> None:
        sig = extract_function_signature("def foo(xs: list[int], k: int): return xs")
        self.assertTrue(sig["valid"])
        self.assertEqual(sig["name"], "foo")
        self.assertEqual(sig["arity"], 2)
        self.assertEqual(sig["args"], ["xs", "k"])

    def test_verify_python_candidate_pass_and_fail(self) -> None:
        code = "def double_pos(xs):\n    return [x * 2 for x in xs if x > 0]"
        ok_res = verify_python_candidate(code, [([1, -2, 3], [2, 6]), ([], [])])
        self.assertTrue(ok_res["ok"])
        self.assertTrue(ok_res["passed"])
        self.assertEqual(ok_res["pass_rate"], 1.0)

        fail_res = verify_python_candidate(code, [([1, 0, -1], [2, 0])])
        self.assertTrue(fail_res["ok"])
        self.assertFalse(fail_res["passed"])
        self.assertEqual(len(fail_res["failures"]), 1)

    def test_distinguish_finds_boundary_difference(self) -> None:
        # Both agree on [1, 2, 3], disagree on empty list or negative values
        cand_a = "def safe_max(xs):\n    return max(xs) if xs else 0"
        cand_b = "def safe_max(xs):\n    return max(xs) if xs else -1"
        res = distinguish_python_candidates(
            [cand_a, cand_b],
            examples=[([1, 2, 3], 3)],
            input_types=["list[int]"],
            timeout_seconds=4.0,
        )
        self.assertEqual(res["status"], "distinguished")
        self.assertEqual(res["best_probe_input"], [])
        self.assertGreater(res["information_gain"], 0.0)
        self.assertEqual(res["candidate_outputs"]["candidate_0"], 0)
        self.assertEqual(res["candidate_outputs"]["candidate_1"], -1)

    def test_distinguish_reports_agreed_for_equivalent_candidates(self) -> None:
        cand_a = "def inc(x):\n    return x + 1"
        cand_b = "def inc(x):\n    return 1 + x"
        res = distinguish_python_candidates(
            [cand_a, cand_b],
            examples=[(2, 3)],
            input_types=["int"],
            timeout_seconds=4.0,
        )
        self.assertEqual(res["status"], "agreed")
        self.assertIsNone(res["best_probe_input"])


if __name__ == "__main__":
    unittest.main()

