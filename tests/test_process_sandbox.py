"""Unit tests for hard-isolated subprocess ProcessSandbox."""

import unittest

from eve3.system1_proposer.process_sandbox import ProcessSandbox, validate_python_pure_ast


class TestProcessSandbox(unittest.TestCase):
    def setUp(self) -> None:
        self.sandbox = ProcessSandbox(timeout_seconds=1.0)

    def test_python_pure_safe_execution(self) -> None:
        code = "def add_one(xs):\n    return [x + 1 for x in xs]"
        res = self.sandbox.run_batch(code, [[1, 2], []], mode="python_pure")
        self.assertTrue(res.ok)
        self.assertEqual([it.output for it in res.items], [[2, 3], []])

    def test_python_pure_multi_arg_tuple_and_dict(self) -> None:
        code = "def combine(a, b):\n    return a * 10 + b"
        res = self.sandbox.run_batch(code, [(2, 3), {"a": 4, "b": 5}], mode="python_pure")
        self.assertTrue(res.ok)
        self.assertEqual([it.output for it in res.items], [23, 45])

    def test_ast_security_blocks_unsafe_code(self) -> None:
        unsafe_snippets = [
            "import os\ndef f(x): return x",
            "def f(x): return eval('1+1')",
            "def f(x): return open('/etc/passwd').read()",
            "def f(x): return x.__class__.__bases__",
            "def f(x): return __import__('os').system('echo hi')",
        ]
        for snippet in unsafe_snippets:
            ok, _, err = validate_python_pure_ast(snippet)
            self.assertFalse(ok, f"Should reject unsafe snippet: {snippet}")
            self.assertIsNotNone(err)
            res = self.sandbox.run_single(snippet, 1, mode="python_pure")
            self.assertFalse(res.ok)
            self.assertEqual(res.error_type, "SecurityError")

    def test_hard_timeout_kills_infinite_loop(self) -> None:
        code = "def spin(x):\n    while True:\n        pass"
        res = self.sandbox.run_single(code, 0, mode="python_pure", timeout_seconds=0.4)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "TimeoutError")

    def test_output_size_bomb_blocked(self) -> None:
        code = "def boom(n):\n    return [0] * n"
        res = self.sandbox.run_single(code, 100000, mode="python_pure")
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "ValueError")

    def test_dsl_mode_execution(self) -> None:
        res = self.sandbox.run_batch("(map (lambda (v) (+ v 1)) x)", [[1, 2, 3], []], mode="dsl")
        self.assertTrue(res.ok)
        self.assertEqual([it.output for it in res.items], [[2, 3, 4], []])


if __name__ == "__main__":
    unittest.main()

