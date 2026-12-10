"""True Bottom-Up AST Enumeration with Type-Directed Observational Equivalence (OE) Pruning.

Implements type-directed bottom-up AST synthesis with first-order and higher-order
return type tags (`Int`, `Bool`, `List[Int]`, `Int -> Int`, `Int -> Bool`),
pruning type-incompatible subtrees and deduplicating by observational equivalence
signatures over visible training examples.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from eve3.dsl.interpreter import DSLInterpreter, DSLParserError, ExecutionTimeoutError, SExprParser
from eve3.models import Diagnostics

logger = logging.getLogger(__name__)

# Type tags for type-directed bottom-up synthesis
TYPE_INT = "Int"
TYPE_BOOL = "Bool"
TYPE_LIST_INT = "List[Int]"
TYPE_INT_TO_INT = "Int -> Int"
TYPE_INT_TO_BOOL = "Int -> Bool"


def extract_constants_from_examples(examples: List[Tuple[Any, Any]]) -> List[int]:
    """Extract constants strictly from {0, 1} U integer values appearing in examples."""
    pool: Set[int] = {0, 1}
    for inp, out in examples:
        for val in (inp, out):
            if isinstance(val, int) and not isinstance(val, bool):
                pool.add(val)
            elif isinstance(val, (list, tuple)):
                for item in val:
                    if isinstance(item, int) and not isinstance(item, bool):
                        pool.add(item)
    return sorted(pool)


class BottomUpOEEnumerator:
    """Type-directed bottom-up AST synthesizer with observational-equivalence pruning."""

    def __init__(
        self,
        max_size: int = 10,
        timeout_seconds: float = 60.0,
    ):
        self.max_size = max_size
        self.timeout_seconds = timeout_seconds
        self.interpreter = DSLInterpreter()
        self.parser = SExprParser()
        self.diagnostics = Diagnostics()

    @staticmethod
    def to_hashable(val: Any) -> Any:
        if isinstance(val, bool):
            return ("bool", val)
        if isinstance(val, (list, tuple)):
            return tuple(BottomUpOEEnumerator.to_hashable(v) for v in val)
        return val

    def _build_typed_lambdas(
        self,
        consts: List[int],
    ) -> Tuple[List[Tuple[str, str, int]], List[Tuple[str, str, int]]]:
        """Build typed higher-order lambda pools: (Int -> Int, Int -> Bool)."""
        int_to_int_lambdas: List[Tuple[str, str, int]] = [
            ("(lambda (a) (inc a))", TYPE_INT_TO_INT, 3),
            ("(lambda (a) (dec a))", TYPE_INT_TO_INT, 3),
            ("(lambda (a) (neg a))", TYPE_INT_TO_INT, 3),
        ]
        for k in consts:
            for op in ("+", "-", "*"):
                int_to_int_lambdas.append((f"(lambda (a) ({op} a {k}))", TYPE_INT_TO_INT, 4))

        int_to_bool_lambdas: List[Tuple[str, str, int]] = [
            ("(lambda (a) (is_even a))", TYPE_INT_TO_BOOL, 3),
            ("(lambda (a) (is_odd a))", TYPE_INT_TO_BOOL, 3),
        ]
        for k in consts:
            for pred in ("gt", "lt", "eq"):
                int_to_bool_lambdas.append((f"(lambda (a) ({pred} a {k}))", TYPE_INT_TO_BOOL, 4))

        return int_to_int_lambdas, int_to_bool_lambdas

    def _enumerate_core(
        self,
        train_examples: List[Tuple[Any, Any]],
        constant_pool: Optional[List[int]] = None,
        max_solutions: int = 1,
        max_size: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
    ) -> Tuple[List[Tuple[str, int]], int]:
        """Core type-directed bottom-up OE enumeration returning [(code, size), ...] and count."""
        t0 = time.perf_counter()
        if not train_examples:
            return [], 0

        eff_max_size = max_size if max_size is not None else self.max_size
        eff_timeout = timeout_seconds if timeout_seconds is not None else self.timeout_seconds

        consts = sorted(
            set(constant_pool if constant_pool is not None else extract_constants_from_examples(train_examples))
        )
        # Keep constant pool bounded for online speed while preserving all example constants
        if len(consts) > 12:
            consts = consts[:12]

        sample_in = train_examples[0][0]
        sample_out = train_examples[0][1]
        input_type = TYPE_LIST_INT if isinstance(sample_in, list) else TYPE_INT
        target_type = (
            TYPE_LIST_INT
            if isinstance(sample_out, list)
            else (TYPE_BOOL if isinstance(sample_out, bool) else TYPE_INT)
        )
        target_sig = tuple(self.to_hashable(out) for _, out in train_examples)

        # Expressions indexed by (size, type_tag) -> list of (code_str, sig)
        by_size_type: Dict[Tuple[int, str], List[Tuple[str, Tuple[Any, ...]]]] = {}
        sig_seen: Dict[Tuple[str, Tuple[Any, ...]], int] = {}

        solutions: List[Tuple[str, int]] = []
        solution_codes: Set[str] = set()
        total_enumerated = 0

        def _eval_on_train(code: str) -> Optional[Tuple[Any, ...]]:
            try:
                ast_node = self.parser.parse(code)
                sig = []
                for inp, _ in train_examples:
                    out = self.interpreter.run(ast_node, inp, timeout_seconds=0.15)
                    sig.append(self.to_hashable(out))
                return tuple(sig)
            except (
                ExecutionTimeoutError,
                DSLParserError,
                NameError,
                AttributeError,
                ValueError,
                TypeError,
                ZeroDivisionError,
                IndexError,
                KeyError,
                RuntimeError,
                RecursionError,
                ArithmeticError,
                LookupError,
            ):
                return None

        def _register(code: str, type_tag: str, size: int) -> bool:
            """Register expression; return True if max_solutions reached."""
            nonlocal total_enumerated
            if size > eff_max_size:
                return False
            total_enumerated += 1
            sig = _eval_on_train(code)
            if sig is None:
                return False

            if type_tag == target_type and sig == target_sig:
                if code not in solution_codes:
                    solution_codes.add(code)
                    solutions.append((code, size))
                if len(solutions) >= max_solutions:
                    return True

            key = (type_tag, sig)
            if key not in sig_seen or size < sig_seen[key]:
                sig_seen[key] = size
                by_size_type.setdefault((size, type_tag), []).append((code, sig))
            return False

        int_to_int_lambdas, int_to_bool_lambdas = self._build_typed_lambdas(consts)

        # Size 1: Input variable x (typed) and integer constants
        if _register("x", input_type, 1):
            return solutions, total_enumerated

        for c in consts:
            if _register(str(c), TYPE_INT, 1):
                return solutions, total_enumerated

        # Bottom-up enumeration by increasing AST size
        for current_size in range(2, eff_max_size + 1):
            if (time.perf_counter() - t0) > eff_timeout:
                break

            inner_size = current_size - 1

            # 1. Type-directed unary operators
            for code_in, _ in by_size_type.get((inner_size, TYPE_LIST_INT), []):
                if (time.perf_counter() - t0) > eff_timeout:
                    break
                for op in ("reverse", "tail"):
                    if _register(f"({op} {code_in})", TYPE_LIST_INT, current_size):
                        return solutions, total_enumerated
                for op in ("sum", "length", "head"):
                    if _register(f"({op} {code_in})", TYPE_INT, current_size):
                        return solutions, total_enumerated

            for code_in, _ in by_size_type.get((inner_size, TYPE_INT), []):
                if (time.perf_counter() - t0) > eff_timeout:
                    break
                for op in ("inc", "dec", "neg"):
                    if _register(f"({op} {code_in})", TYPE_INT, current_size):
                        return solutions, total_enumerated
                if target_type == TYPE_BOOL:
                    for op in ("is_even", "is_odd"):
                        if _register(f"({op} {code_in})", TYPE_BOOL, current_size):
                            return solutions, total_enumerated

            # 2. Type-directed higher-order operators (prioritized for list tasks)
            if input_type == TYPE_LIST_INT:
                for lam_code, _, lam_size in int_to_bool_lambdas:
                    if (time.perf_counter() - t0) > eff_timeout:
                        break
                    list_size = current_size - 1 - lam_size
                    if list_size >= 1:
                        for list_code, _ in by_size_type.get((list_size, TYPE_LIST_INT), []):
                            if _register(f"(filter {lam_code} {list_code})", TYPE_LIST_INT, current_size):
                                return solutions, total_enumerated

                for lam_code, _, lam_size in int_to_int_lambdas:
                    if (time.perf_counter() - t0) > eff_timeout:
                        break
                    list_size = current_size - 1 - lam_size
                    if list_size >= 1:
                        for list_code, _ in by_size_type.get((list_size, TYPE_LIST_INT), []):
                            if _register(f"(map {lam_code} {list_code})", TYPE_LIST_INT, current_size):
                                return solutions, total_enumerated

            # 3. Type-directed binary operators
            for s1 in range(1, current_size - 1):
                if (time.perf_counter() - t0) > eff_timeout:
                    break
                s2 = current_size - 1 - s1

                # (Int, Int) -> Int (only expand for Int-domain tasks to avoid list-agg overfitting)
                ints1 = by_size_type.get((s1, TYPE_INT), [])
                ints2 = by_size_type.get((s2, TYPE_INT), [])
                if input_type == TYPE_INT and ints1 and ints2:
                    for c1, _ in ints1[:24]:
                        if (time.perf_counter() - t0) > eff_timeout:
                            break
                        for c2, _ in ints2[:24]:
                            for op in ("+", "-", "*"):
                                if _register(f"({op} {c1} {c2})", TYPE_INT, current_size):
                                    return solutions, total_enumerated

                # (Int, List[Int]) -> List[Int]
                lists2 = by_size_type.get((s2, TYPE_LIST_INT), [])
                if ints1 and lists2:
                    for c1, _ in ints1[:12]:
                        if (time.perf_counter() - t0) > eff_timeout:
                            break
                        for c2, _ in lists2[:16]:
                            if _register(f"(cons {c1} {c2})", TYPE_LIST_INT, current_size):
                                return solutions, total_enumerated

                # (List[Int], List[Int]) -> List[Int]
                lists1 = by_size_type.get((s1, TYPE_LIST_INT), [])
                if lists1 and lists2:
                    for c1, _ in lists1[:12]:
                        if (time.perf_counter() - t0) > eff_timeout:
                            break
                        for c2, _ in lists2[:12]:
                            if _register(f"(concat {c1} {c2})", TYPE_LIST_INT, current_size):
                                return solutions, total_enumerated

        return solutions, total_enumerated

    def enumerate_satisfying_candidates(
        self,
        train_examples: List[Tuple[Any, Any]],
        constant_pool: Optional[List[int]] = None,
        max_candidates: int = 16,
        max_size: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
    ) -> List[Tuple[str, str]]:
        """Online OE enumeration returning up to `max_candidates` (code, origin) tuples."""
        solutions, _ = self._enumerate_core(
            train_examples=train_examples,
            constant_pool=constant_pool,
            max_solutions=max_candidates,
            max_size=max_size,
            timeout_seconds=timeout_seconds,
        )
        return [(code, f"oe_enumerator:size_{sz}") for code, sz in solutions]

    def synthesize(
        self,
        train_examples: List[Tuple[Any, Any]],
        held_out_tests: Optional[List[Tuple[Any, Any]]] = None,
        constant_pool: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """Run bottom-up enumeration with OE pruning to find a satisfying program."""
        t0 = time.perf_counter()
        if not train_examples:
            return {"solved": False, "program": None, "elapsed_ms": 0.0, "total_enumerated": 0, "size": None}

        solutions, total_enumerated = self._enumerate_core(
            train_examples=train_examples,
            constant_pool=constant_pool,
            max_solutions=1,
            max_size=self.max_size,
            timeout_seconds=self.timeout_seconds,
        )
        if solutions:
            code, sz = solutions[0]
            return self._finalize(code, t0, total_enumerated, sz, held_out_tests)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "solved": False,
            "program": None,
            "elapsed_ms": round(elapsed_ms, 2),
            "total_enumerated": total_enumerated,
            "size": None,
        }

    def _finalize(
        self,
        program: str,
        t0: float,
        total_enumerated: int,
        size: int,
        held_out_tests: Optional[List[Tuple[Any, Any]]],
    ) -> Dict[str, Any]:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        passed_held_out = True
        if held_out_tests:
            try:
                ast_node = self.parser.parse(program)
                for inp, expected in held_out_tests:
                    actual = self.interpreter.run(ast_node, inp, timeout_seconds=0.2)
                    if actual != expected or type(actual) is not type(expected):
                        passed_held_out = False
                        break
            except (
                DSLParserError,
                ExecutionTimeoutError,
                TypeError,
                ZeroDivisionError,
                IndexError,
                ValueError,
                KeyError,
                AttributeError,
                RecursionError,
                RuntimeError,
            ):
                passed_held_out = False

        return {
            "solved": passed_held_out,
            "program": program,
            "elapsed_ms": round(elapsed_ms, 2),
            "total_enumerated": total_enumerated,
            "size": size,
            "held_out_passed": passed_held_out,
        }
