"""Pure Python function domain: signature inference, sandboxed verification,
and hybrid Bayesian Information Gain distinguishing probe synthesis.
"""

from __future__ import annotations

import ast
import math
import time
from typing import Any, Dict, List, Optional, Tuple

from eve3.system1_proposer.process_sandbox import ProcessSandbox, validate_python_pure_ast
from eve3.system2_falsifier.bayesian_prober import entropy, renormalize


def extract_function_signature(code: str) -> Dict[str, Any]:
    """Extract function name, argument names, arity, and annotation hints."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return {"valid": False, "error": f"SyntaxError: {exc.msg}", "name": None, "args": [], "arity": 0, "annotations": []}

    if len(tree.body) != 1:
        return {"valid": False, "error": "Expected a single function or lambda.", "name": None, "args": [], "arity": 0, "annotations": []}

    stmt = tree.body[0]
    if isinstance(stmt, ast.FunctionDef):
        arg_names = [a.arg for a in stmt.args.args]
        ann_strs = [ast.unparse(a.annotation) if a.annotation is not None else "" for a in stmt.args.args]
        return {
            "valid": True,
            "error": None,
            "name": stmt.name,
            "args": arg_names,
            "arity": len(arg_names),
            "annotations": ann_strs,
        }
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Lambda):
        arg_names = [a.arg for a in stmt.value.args.args]
        return {
            "valid": True,
            "error": None,
            "name": "<lambda>",
            "args": arg_names,
            "arity": len(arg_names),
            "annotations": [""] * len(arg_names),
        }
    return {"valid": False, "error": "Not a function or lambda.", "name": None, "args": [], "arity": 0, "annotations": []}


def _infer_type_tag(value: Any, annotation: str = "") -> str:
    """Infer coarse type tag from an example value or type annotation string."""
    ann = (annotation or "").strip().lower()
    if ann in ("int", "integer"):
        return "int"
    if ann in ("float", "number"):
        return "float"
    if ann in ("bool", "boolean"):
        return "bool"
    if ann in ("str", "string"):
        return "str"
    if ann.startswith("list[str]") or ann == "list[str]":
        return "list[str]"
    if ann.startswith("list[float]"):
        return "list[float]"
    if ann.startswith("list") or ann.startswith("sequence"):
        return "list[int]"
    if ann.startswith("dict"):
        return "dict"

    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        if value and isinstance(value[0], str):
            return "list[str]"
        if value and isinstance(value[0], float):
            return "list[float]"
        return "list[int]"
    if isinstance(value, dict):
        return "dict"
    return "int"


def _boundary_values_for_type(type_tag: str, seed_values: List[Any]) -> List[Any]:
    """Generate high-signal boundary inputs for a given coarse type tag."""
    if type_tag == "int":
        base = [0, 1, -1, 2, -2, 3, 5, -5, 10, -10, 100, -100]
        extra: List[Any] = []
        for s in seed_values:
            if isinstance(s, int) and not isinstance(s, bool):
                extra.extend([s - 1, s + 1, -s, s * 2])
        return _dedupe_values(base + extra)
    if type_tag == "float":
        return [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, 2.5, 100.0, -100.0]
    if type_tag == "bool":
        return [True, False]
    if type_tag == "str":
        base = ["", " ", "a", "A", "ab", "ba", "123", " hello ", "a,b", "Hello World", "0", "-1"]
        extra = []
        for s in seed_values:
            if isinstance(s, str):
                extra.extend([s.strip(), s.lower(), s.upper(), s + "!", ""])
        return _dedupe_values(base + extra)
    if type_tag == "list[str]":
        return [[], [""], ["a"], ["a", "b"], ["b", "a"], ["a", "a"], [" ", "x"], ["A", "b", "c"]]
    if type_tag == "list[float]":
        return [[], [0.0], [-1.0], [1.5, -0.5], [1.0, 1.0], [2.5, 0.5, -1.5]]
    if type_tag == "dict":
        return [{}, {"a": 1}, {"a": 0}, {"a": -1, "b": 2}, {"a": 1, "b": 1}]
    # Default: list[int]
    base = [
        [],
        [0],
        [1],
        [-1],
        [0, 0],
        [1, 1],
        [1, 2],
        [2, 1],
        [-1, 1],
        [-2, -1],
        [0, 1, 2],
        [3, 1, 2],
        [-3, 0, 3],
        [2, 4, 6],
        [1, 3, 5],
        [1, 2, 2, 3],
    ]
    extra = []
    for s in seed_values:
        if isinstance(s, list):
            extra.append(list(reversed(s)))
            if s:
                extra.append(s[:-1])
                extra.append(s + [0])
                extra.append([-x if isinstance(x, int) and not isinstance(x, bool) else x for x in s])
    return _dedupe_values(base + extra)


def _dedupe_values(values: List[Any]) -> List[Any]:
    seen = set()
    out: List[Any] = []
    for v in values:
        key = repr(v)
        if key not in seen:
            seen.add(key)
            out.append(v)
    return out


def _sample_hypothesis_inputs(type_tags: List[str], max_samples: int, seed: int = 42) -> List[Any]:
    """Deterministically sample additional diverse probe inputs via Hypothesis if installed."""
    try:
        from hypothesis import strategies as st
        import random
    except ImportError:
        return []

    def strat_for(tag: str):
        if tag == "int":
            return st.integers(min_value=-50, max_value=50)
        if tag == "float":
            return st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False)
        if tag == "bool":
            return st.booleans()
        if tag == "str":
            return st.text(alphabet="abcABC012 _-", min_size=0, max_size=8)
        if tag == "list[str]":
            return st.lists(st.text(alphabet="ab0 ", min_size=0, max_size=4), min_size=0, max_size=5)
        if tag == "list[float]":
            return st.lists(st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False), min_size=0, max_size=5)
        if tag == "dict":
            return st.dictionaries(st.text(alphabet="ab", min_size=1, max_size=2), st.integers(-10, 10), max_size=4)
        return st.lists(st.integers(min_value=-10, max_value=10), min_size=0, max_size=6)

    strats = [strat_for(t) for t in type_tags]
    combined = strats[0] if len(strats) == 1 else st.tuples(*strats)

    # Use a deterministic PRNG with hypothesis .example() fallback or deterministic DataObject sampling
    samples: List[Any] = []
    rng = random.Random(seed)
    try:
        from hypothesis import given, settings, HealthCheck
        collected: List[Any] = []

        @settings(
            max_examples=max_samples,
            deadline=None,
            derandomize=True,
            database=None,
            suppress_health_check=list(HealthCheck),
        )
        @given(combined)
        def _collect(val):
            collected.append(val)

        _collect()
        samples.extend(collected)
    except (TypeError, ValueError, RuntimeError, ArithmeticError, LookupError):
        # Fallback: simple deterministic random sampling matching type_tags
        for _ in range(max_samples):
            vals = []
            for tag in type_tags:
                if tag == "int":
                    vals.append(rng.randint(-20, 20))
                elif tag == "float":
                    vals.append(round(rng.uniform(-10.0, 10.0), 2))
                elif tag == "bool":
                    vals.append(rng.choice([True, False]))
                elif tag == "str":
                    vals.append("".join(rng.choices("abc01 _", k=rng.randint(0, 6))))
                elif tag == "list[int]":
                    vals.append([rng.randint(-10, 10) for _ in range(rng.randint(0, 6))])
                else:
                    vals.append([])
            samples.append(vals[0] if len(vals) == 1 else tuple(vals))
    return samples


def _build_probe_pool(
    candidates: List[str],
    examples: List[Tuple[Any, Any]],
    input_types: Optional[List[str]] = None,
    max_probes: int = 64,
) -> List[Any]:
    """Construct a deduplicated boundary + Hypothesis probe pool for candidate functions."""
    sig = extract_function_signature(candidates[0]) if candidates else {"arity": 1, "annotations": []}
    arity = max(1, int(sig.get("arity") or 1))
    annotations = list(sig.get("annotations") or [])

    if input_types:
        type_tags = [_infer_type_tag(None, t) for t in input_types]
        if len(type_tags) < arity:
            type_tags.extend(["int"] * (arity - len(type_tags)))
        type_tags = type_tags[:arity]
    else:
        type_tags = []
        for arg_idx in range(arity):
            sample_val = None
            for inp, _ in examples:
                if arity == 1:
                    sample_val = inp
                elif isinstance(inp, (list, tuple)) and len(inp) > arg_idx:
                    sample_val = inp[arg_idx]
                if sample_val is not None:
                    break
            ann = annotations[arg_idx] if arg_idx < len(annotations) else ""
            type_tags.append(_infer_type_tag(sample_val, ann))

    existing_keys = {repr(inp) for inp, _ in examples}
    probes: List[Any] = []

    if arity == 1:
        seeds = [inp for inp, _ in examples]
        boundary = _boundary_values_for_type(type_tags[0], seeds)
        probes.extend(boundary)
    else:
        per_arg = []
        for arg_idx in range(arity):
            seeds = [
                inp[arg_idx]
                for inp, _ in examples
                if isinstance(inp, (list, tuple)) and len(inp) > arg_idx
            ]
            per_arg.append(_boundary_values_for_type(type_tags[arg_idx], seeds)[:6])
        # Build diagonal + cartesian boundary tuples
        import itertools
        for combo in itertools.product(*per_arg):
            probes.append(tuple(combo))
            if len(probes) >= max_probes // 2 + 8:
                break

    # Supplement with deterministic Hypothesis samples
    remaining = max(0, max_probes - len(probes))
    if remaining > 0:
        probes.extend(_sample_hypothesis_inputs(type_tags, max_samples=max(remaining, 16)))

    # Deduplicate and exclude already-known examples
    deduped: List[Any] = []
    seen = set(existing_keys)
    for p in probes:
        key = repr(p)
        if key not in seen:
            seen.add(key)
            deduped.append(p)
            if len(deduped) >= max_probes:
                break
    return deduped


def verify_python_candidate(
    code: str,
    examples: List[Tuple[Any, Any]],
    timeout_seconds: float = 1.5,
) -> Dict[str, Any]:
    """Verify a pure Python candidate against examples in a hard-isolated subprocess."""
    valid, _, err = validate_python_pure_ast(code)
    if not valid:
        return {
            "ok": False,
            "passed": False,
            "passed_count": 0,
            "total_count": len(examples),
            "pass_rate": 0.0,
            "error_type": "SecurityError",
            "error_message": err,
            "failures": [],
            "elapsed_ms": 0.0,
        }

    sandbox = ProcessSandbox(timeout_seconds=timeout_seconds)
    inputs = [ex[0] for ex in examples]
    batch = sandbox.run_batch(code, inputs, mode="python_pure", timeout_seconds=timeout_seconds)

    if not batch.ok:
        return {
            "ok": False,
            "passed": False,
            "passed_count": 0,
            "total_count": len(examples),
            "pass_rate": 0.0,
            "error_type": batch.error_type,
            "error_message": batch.error_message,
            "failures": [],
            "elapsed_ms": batch.elapsed_ms,
        }

    passed_count = 0
    failures: List[Dict[str, Any]] = []
    for (inp, expected), item in zip(examples, batch.items):
        if item.ok and item.output == expected:
            passed_count += 1
        else:
            failures.append(
                {
                    "input": inp,
                    "expected": expected,
                    "actual": item.output if item.ok else None,
                    "error_type": item.error_type,
                    "error_message": item.error_message,
                }
            )

    total = len(examples)
    pass_rate = (passed_count / total) if total > 0 else 1.0
    return {
        "ok": True,
        "passed": passed_count == total,
        "passed_count": passed_count,
        "total_count": total,
        "pass_rate": pass_rate,
        "error_type": None,
        "error_message": None,
        "failures": failures,
        "elapsed_ms": batch.elapsed_ms,
    }


def _compute_probe_ig(outputs_by_cand: List[Tuple[bool, Any, Optional[str]]]) -> Tuple[float, int]:
    """Compute exact closed-form Bayesian IG (uniform prior) and distinct partition count."""
    n = len(outputs_by_cand)
    if n <= 1:
        return 0.0, 1
    beliefs = [1.0 / n] * n
    groups: Dict[str, List[int]] = {}
    for idx, (ok, val, err_type) in enumerate(outputs_by_cand):
        key = repr(val) if ok else f"__ERROR_{err_type}_{idx}__"
        groups.setdefault(key, []).append(idx)

    if len(groups) <= 1:
        return 0.0, 1

    h_prior = entropy(beliefs)
    cond_h = 0.0
    for idxs in groups.values():
        q_v = sum(beliefs[i] for i in idxs)
        sub = renormalize(beliefs, idxs)
        cond_h += q_v * entropy(sub)
    ig = max(0.0, h_prior - cond_h)
    return ig, len(groups)


def distinguish_python_candidates(
    candidates: List[str],
    examples: Optional[List[Tuple[Any, Any]]] = None,
    input_types: Optional[List[str]] = None,
    max_probes: int = 64,
    timeout_seconds: float = 3.0,
) -> Dict[str, Any]:
    """Find highest-information-gain distinguishing probe input across Python candidates."""
    t0 = time.perf_counter()
    known_examples = list(examples or [])
    if not candidates:
        return {
            "status": "no_valid_candidates",
            "best_probe_input": None,
            "candidate_outputs": {},
            "information_gain": 0.0,
            "distinguishes_count": 0,
            "surviving_indices": [],
            "rejected_candidates": {},
            "summary": "No candidates provided.",
            "top_probes": [],
            "probes_evaluated": 0,
            "elapsed_ms": 0.0,
        }

    deadline = t0 + max(0.2, float(timeout_seconds))
    per_cand_timeout = max(0.3, min(1.5, float(timeout_seconds) / max(1, len(candidates))))
    sandbox = ProcessSandbox(timeout_seconds=per_cand_timeout)

    # Step 1: Validate & filter candidates against known examples
    surviving_indices: List[int] = []
    rejected: Dict[str, str] = {}
    if known_examples:
        ex_inputs = [ex[0] for ex in known_examples]
        for idx, code in enumerate(candidates):
            if time.perf_counter() >= deadline:
                rejected[f"candidate_{idx}"] = "TimeoutError: budget exhausted during validation"
                continue
            batch = sandbox.run_batch(code, ex_inputs, mode="python_pure", timeout_seconds=per_cand_timeout)
            if not batch.ok:
                rejected[f"candidate_{idx}"] = f"{batch.error_type}: {batch.error_message}"
                continue
            all_match = all(
                it.ok and it.output == exp
                for it, (_, exp) in zip(batch.items, known_examples)
            )
            if all_match:
                surviving_indices.append(idx)
            else:
                rejected[f"candidate_{idx}"] = "Failed one or more provided examples."
    else:
        for idx, code in enumerate(candidates):
            valid, _, err = validate_python_pure_ast(code)
            if valid:
                surviving_indices.append(idx)
            else:
                rejected[f"candidate_{idx}"] = f"SecurityError: {err}"

    if len(surviving_indices) == 0:
        return {
            "status": "no_valid_candidates",
            "best_probe_input": None,
            "candidate_outputs": {},
            "information_gain": 0.0,
            "distinguishes_count": 0,
            "surviving_indices": [],
            "rejected_candidates": rejected,
            "summary": "No candidates passed validation and the provided examples.",
            "top_probes": [],
            "probes_evaluated": 0,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    if len(surviving_indices) == 1:
        return {
            "status": "agreed",
            "best_probe_input": None,
            "candidate_outputs": {},
            "information_gain": 0.0,
            "distinguishes_count": 1,
            "surviving_indices": surviving_indices,
            "rejected_candidates": rejected,
            "summary": f"Only candidate_{surviving_indices[0]} satisfied the provided examples; no ambiguity remains.",
            "top_probes": [],
            "probes_evaluated": 0,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    # Step 2: Build probe pool and execute surviving candidates in batches
    surviving_codes = [candidates[i] for i in surviving_indices]
    probe_pool = _build_probe_pool(
        surviving_codes, known_examples, input_types=input_types, max_probes=max_probes
    )

    cand_results: Dict[int, List[Tuple[bool, Any, Optional[str]]]] = {}
    for idx in surviving_indices:
        rem = deadline - time.perf_counter()
        if rem <= 0.1:
            break
        run_t = max(0.25, min(per_cand_timeout, rem))
        batch = sandbox.run_batch(candidates[idx], probe_pool, mode="python_pure", timeout_seconds=run_t)
        if not batch.ok:
            rejected[f"candidate_{idx}"] = f"{batch.error_type}: {batch.error_message}"
            continue
        cand_results[idx] = [
            (it.ok, it.output, it.error_type) for it in batch.items
        ]

    active_indices = [i for i in surviving_indices if i in cand_results]
    if len(active_indices) < 2:
        return {
            "status": "agreed" if len(active_indices) == 1 else "no_valid_candidates",
            "best_probe_input": None,
            "candidate_outputs": {},
            "information_gain": 0.0,
            "distinguishes_count": len(active_indices),
            "surviving_indices": active_indices,
            "rejected_candidates": rejected,
            "summary": "Fewer than 2 candidates completed probe evaluation within timeout.",
            "top_probes": [],
            "probes_evaluated": 0,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    # Step 3: Score every probe using closed-form Bayesian Information Gain
    scored_probes: List[Dict[str, Any]] = []
    for p_idx, probe_val in enumerate(probe_pool):
        outputs_tuple = [cand_results[c_idx][p_idx] for c_idx in active_indices]
        ig, n_groups = _compute_probe_ig(outputs_tuple)
        if ig > 0.0:
            out_map = {}
            for c_idx, (ok, val, err_type) in zip(active_indices, outputs_tuple):
                out_map[f"candidate_{c_idx}"] = val if ok else f"<ERROR:{err_type}>"
            # Prefer smaller, simpler probes when IG ties
            simplicity = len(repr(probe_val))
            scored_probes.append(
                {
                    "probe_input": probe_val,
                    "information_gain": round(ig, 6),
                    "distinguishes_count": n_groups,
                    "candidate_outputs": out_map,
                    "_sort_key": (-round(ig, 6), -n_groups, simplicity),
                }
            )

    scored_probes.sort(key=lambda d: d["_sort_key"])
    for item in scored_probes:
        item.pop("_sort_key", None)

    elapsed = (time.perf_counter() - t0) * 1000.0
    if not scored_probes:
        return {
            "status": "agreed",
            "best_probe_input": None,
            "candidate_outputs": {},
            "information_gain": 0.0,
            "distinguishes_count": 1,
            "surviving_indices": active_indices,
            "rejected_candidates": rejected,
            "summary": f"All {len(active_indices)} candidates agreed on {len(probe_pool)} tested probes.",
            "top_probes": [],
            "probes_evaluated": len(probe_pool),
            "elapsed_ms": elapsed,
        }

    best = scored_probes[0]
    diff_preview = ", ".join(f"{k} -> {v!r}" for k, v in best["candidate_outputs"].items())
    summary = (
        f"Found distinguishing input {best['probe_input']!r} "
        f"(IG={best['information_gain']:.3f} bits, {best['distinguishes_count']} distinct outcomes): "
        f"{diff_preview}. Ask the user or oracle which output is expected."
    )
    return {
        "status": "distinguished",
        "best_probe_input": best["probe_input"],
        "candidate_outputs": best["candidate_outputs"],
        "information_gain": best["information_gain"],
        "distinguishes_count": best["distinguishes_count"],
        "surviving_indices": active_indices,
        "rejected_candidates": rejected,
        "summary": summary,
        "top_probes": scored_probes[:5],
        "probes_evaluated": len(probe_pool),
        "elapsed_ms": elapsed,
    }

