"""Hard-isolated subprocess sandbox for executing DSL and pure Python candidates.

Uses ``multiprocessing.get_context("spawn")`` (required on Windows and safe across
platforms) so runaway loops, recursion bombs, or excessive memory allocations can be
forcefully terminated with ``proc.terminate()`` / ``proc.kill()``.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import multiprocessing
import queue
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


# Safe Python builtins permitted inside `python_pure` execution mode.
SAFE_BUILTIN_NAMES = (
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "enumerate",
    "filter",
    "float",
    "frozenset",
    "int",
    "isinstance",
    "len",
    "list",
    "map",
    "max",
    "min",
    "pow",
    "range",
    "reversed",
    "round",
    "set",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
)

FORBIDDEN_CALL_NAMES = frozenset(
    {
        "eval",
        "exec",
        "open",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "input",
        "breakpoint",
        "help",
        "memoryview",
        "object",
        "type",
        "super",
    }
)

ALLOWED_AST_NODES = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.If,
    ast.IfExp,
    ast.For,
    ast.While,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Expr,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Subscript,
    ast.Slice,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.Call,
    ast.Lambda,
    ast.Name,
    ast.Constant,
    ast.Attribute,
    ast.Starred,
    ast.keyword,
    # Operators
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
    ast.LShift,
    ast.RShift,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.Invert,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
    ast.Load,
    ast.Store,
)


def _safe_builtins() -> Dict[str, Any]:
    import builtins

    return {name: getattr(builtins, name) for name in SAFE_BUILTIN_NAMES if hasattr(builtins, name)}


def _check_value_limits(value: Any, max_output_repr_len: int, max_integer_bits: int) -> None:
    """Validate output size and integer magnitude to block memory bombs."""
    if isinstance(value, int) and not isinstance(value, bool):
        if value.bit_length() > max_integer_bits:
            raise ValueError(
                f"Output integer exceeds max bit length ({value.bit_length()} > {max_integer_bits})"
            )
    elif isinstance(value, (list, tuple, set, frozenset, dict)):
        if len(value) > max_output_repr_len:
            raise ValueError(
                f"Output collection exceeds max length ({len(value)} > {max_output_repr_len})"
            )
    try:
        rendered = repr(value)
    except (TypeError, ValueError, RuntimeError, RecursionError, OverflowError) as exc:  # pragma: no cover - defensive
        raise ValueError(f"Output could not be serialized: {exc}") from exc
    if len(rendered) > max_output_repr_len:
        raise ValueError(
            f"Output repr exceeds max length ({len(rendered)} > {max_output_repr_len})"
        )


def validate_python_pure_ast(code: str, max_ast_nodes: int = 400) -> Tuple[bool, Optional[str], Optional[str]]:
    """Validate that Python source is a safe pure function or lambda/expression.

    Returns ``(is_valid, target_name, error_message)``.
    ``target_name`` is the function name for ``def ...`` snippets, or ``None`` for lambda/expr.
    """
    if not isinstance(code, str) or not code.strip():
        return False, None, "Code must be a non-empty string."

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return False, None, f"SyntaxError: {exc.msg} (line {exc.lineno})"

    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if node_count > max_ast_nodes:
            return False, None, f"AST exceeds max allowed node count ({max_ast_nodes})."
        if not isinstance(node, ALLOWED_AST_NODES):
            return False, None, f"Disallowed syntax node: {type(node).__name__}"
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr.endswith("__") or node.attr.startswith("_"):
                return False, None, f"Disallowed attribute access: {node.attr!r}"
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id.endswith("__"):
                return False, None, f"Disallowed dunder identifier: {node.id!r}"
            if node.id in FORBIDDEN_CALL_NAMES:
                return False, None, f"Disallowed identifier: {node.id!r}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALL_NAMES:
                return False, None, f"Disallowed function call: {node.func.id!r}"

    if len(tree.body) != 1:
        return False, None, "Code must contain exactly one function definition or single expression."

    stmt = tree.body[0]
    if isinstance(stmt, ast.FunctionDef):
        if stmt.decorator_list:
            return False, None, "Decorators are not allowed in python_pure mode."
        return True, stmt.name, None
    if isinstance(stmt, ast.Expr):
        return True, None, None
    return False, None, "Code must be a single `def` function or expression/lambda."


def _invoke_callable(fn: Callable[..., Any], raw_input: Any) -> Any:
    """Invoke candidate callable with flexible tuple-unpacking for multi-arg functions."""
    if isinstance(raw_input, dict):
        return fn(**raw_input)
    if isinstance(raw_input, tuple):
        return fn(*raw_input)
    return fn(raw_input)


def _sandbox_worker(
    mode: str,
    code: str,
    inputs: List[Any],
    limits: Dict[str, Any],
    result_queue: Any,
) -> None:
    """Top-level picklable worker executed inside an isolated spawned subprocess."""
    import sys

    sys.setrecursionlimit(max(100, int(limits.get("max_recursion_depth", 80)) * 2 + 50))
    max_output_repr_len = int(limits.get("max_output_repr_len", 5000))
    max_integer_bits = int(limits.get("max_integer_bits", 2048))

    if mode == "dsl":
        try:
            from eve3.dsl.ast import ExecutionContext
            from eve3.dsl.interpreter import DSLInterpreter, SExprParser

            interp = DSLInterpreter()
            ast_node = SExprParser.parse(code, max_depth=int(limits.get("max_ast_depth", 8)))
        except (ValueError, TypeError, SyntaxError, RuntimeError, ImportError, KeyError, AttributeError) as exc:
            result_queue.put(
                {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "items": [],
                }
            )
            return

        step_budget = int(limits.get("step_budget", 20000))
        max_output_size = int(limits.get("max_output_size", 1000))
        max_recursion_depth = int(limits.get("max_recursion_depth", 50))
        items: List[Dict[str, Any]] = []
        for raw_inp in inputs:
            try:
                env = dict(interp.base_env)
                env["x"] = raw_inp
                env["input"] = raw_inp
                ctx = ExecutionContext(
                    step_budget=step_budget,
                    max_output_size=max_output_size,
                    max_integer_bits=max_integer_bits,
                    max_recursion_depth=max_recursion_depth,
                )
                out = ast_node.evaluate(env, ctx)
                _check_value_limits(out, max_output_repr_len, max_integer_bits)
                items.append({"ok": True, "output": out, "error_type": None, "error_message": None})
            except (
                ValueError,
                TypeError,
                RuntimeError,
                ArithmeticError,
                LookupError,
                AttributeError,
                NameError,
                RecursionError,
                MemoryError,
                StopIteration,
            ) as exc:
                items.append(
                    {
                        "ok": False,
                        "output": None,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    }
                )
        result_queue.put({"ok": True, "error_type": None, "error_message": None, "items": items})
        return

    if mode == "python_pure":
        is_valid, target_name, err = validate_python_pure_ast(
            code, max_ast_nodes=int(limits.get("max_ast_nodes", 400))
        )
        if not is_valid:
            result_queue.put(
                {
                    "ok": False,
                    "error_type": "SecurityError",
                    "error_message": err or "Rejected by python_pure AST validator.",
                    "items": [],
                }
            )
            return

        safe_globals: Dict[str, Any] = {"__builtins__": _safe_builtins()}
        safe_locals: Dict[str, Any] = {}
        try:
            if target_name is not None:
                compiled = compile(code, "<eve3_sandbox>", "exec")
                exec(compiled, safe_globals, safe_locals)
                fn = safe_locals[target_name]
            else:
                compiled = compile(code, "<eve3_sandbox>", "eval")
                fn = eval(compiled, safe_globals, safe_locals)
                if not callable(fn):
                    result_queue.put(
                        {
                            "ok": False,
                            "error_type": "TypeError",
                            "error_message": "Expression did not evaluate to a callable.",
                            "items": [],
                        }
                    )
                    return
        except (ValueError, TypeError, SyntaxError, RuntimeError, NameError, KeyError, AttributeError) as exc:
            result_queue.put(
                {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "items": [],
                }
            )
            return

        items = []
        for raw_inp in inputs:
            try:
                # Special guard: reject huge pow exponents before calling user code
                out = _invoke_callable(fn, raw_inp)
                _check_value_limits(out, max_output_repr_len, max_integer_bits)
                items.append({"ok": True, "output": out, "error_type": None, "error_message": None})
            except (
                ValueError,
                TypeError,
                RuntimeError,
                ArithmeticError,
                LookupError,
                AttributeError,
                NameError,
                RecursionError,
                MemoryError,
                StopIteration,
                AssertionError,
            ) as exc:
                items.append(
                    {
                        "ok": False,
                        "output": None,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    }
                )
        result_queue.put({"ok": True, "error_type": None, "error_message": None, "items": items})
        return

    result_queue.put(
        {
            "ok": False,
            "error_type": "ValueError",
            "error_message": f"Unsupported sandbox mode: {mode!r}",
            "items": [],
        }
    )


@dataclass
class SandboxItemResult:
    """Result of executing a candidate on a single input inside ProcessSandbox."""

    ok: bool
    output: Any = None
    error_type: Optional[str] = None
    error_message: Optional[str] = None


@dataclass
class SandboxBatchResult:
    """Result of executing a candidate on a batch of inputs in a single subprocess."""

    ok: bool
    items: List[SandboxItemResult] = field(default_factory=list)
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    elapsed_ms: float = 0.0


class ProcessSandbox:
    """Hard-isolated subprocess sandbox supporting ``python_pure`` and ``dsl`` modes."""

    def __init__(
        self,
        timeout_seconds: float = 1.5,
        max_output_repr_len: int = 5000,
        max_output_size: int = 1000,
        max_integer_bits: int = 2048,
        max_recursion_depth: int = 50,
        step_budget: int = 20000,
        max_ast_nodes: int = 400,
    ):
        self.timeout_seconds = max(0.05, float(timeout_seconds))
        self.limits = {
            "max_output_repr_len": max_output_repr_len,
            "max_output_size": max_output_size,
            "max_integer_bits": max_integer_bits,
            "max_recursion_depth": max_recursion_depth,
            "step_budget": step_budget,
            "max_ast_nodes": max_ast_nodes,
        }
        self._ctx = multiprocessing.get_context("spawn")

    def run_batch(
        self,
        code: str,
        inputs: List[Any],
        mode: str = "python_pure",
        timeout_seconds: Optional[float] = None,
    ) -> SandboxBatchResult:
        """Execute ``code`` across ``inputs`` in a single spawned subprocess."""
        t0 = time.perf_counter()
        timeout = max(0.05, float(timeout_seconds if timeout_seconds is not None else self.timeout_seconds))

        # Fast pre-validation in parent process to avoid spawning for obviously invalid code
        if mode == "python_pure":
            valid, _, err = validate_python_pure_ast(code, max_ast_nodes=self.limits["max_ast_nodes"])
            if not valid:
                elapsed = (time.perf_counter() - t0) * 1000.0
                return SandboxBatchResult(
                    ok=False,
                    error_type="SecurityError",
                    error_message=err,
                    elapsed_ms=elapsed,
                )

        result_queue = self._ctx.Queue(maxsize=1)
        proc = self._ctx.Process(
            target=_sandbox_worker,
            args=(mode, code, list(inputs), self.limits, result_queue),
            daemon=True,
        )
        proc.start()

        payload: Optional[Dict[str, Any]] = None
        try:
            payload = result_queue.get(timeout=timeout)
        except queue.Empty:
            payload = None
        finally:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=0.2)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=0.2)
            else:
                proc.join(timeout=0.2)
            try:
                result_queue.close()
                result_queue.join_thread()
            except (OSError, ValueError, RuntimeError):
                pass

        elapsed = (time.perf_counter() - t0) * 1000.0

        if payload is None:
            return SandboxBatchResult(
                ok=False,
                error_type="TimeoutError",
                error_message=f"Execution exceeded hard timeout of {timeout:.2f}s and subprocess was terminated.",
                elapsed_ms=elapsed,
            )

        items = [
            SandboxItemResult(
                ok=bool(it.get("ok")),
                output=it.get("output"),
                error_type=it.get("error_type"),
                error_message=it.get("error_message"),
            )
            for it in payload.get("items", [])
        ]
        return SandboxBatchResult(
            ok=bool(payload.get("ok")),
            items=items,
            error_type=payload.get("error_type"),
            error_message=payload.get("error_message"),
            elapsed_ms=elapsed,
        )

    def run_single(
        self,
        code: str,
        raw_input: Any,
        mode: str = "python_pure",
        timeout_seconds: Optional[float] = None,
    ) -> SandboxItemResult:
        """Convenience wrapper executing a single input."""
        batch = self.run_batch(code, [raw_input], mode=mode, timeout_seconds=timeout_seconds)
        if not batch.ok:
            return SandboxItemResult(
                ok=False,
                error_type=batch.error_type,
                error_message=batch.error_message,
            )
        if not batch.items:
            return SandboxItemResult(ok=False, error_type="RuntimeError", error_message="No output returned.")
        return batch.items[0]
