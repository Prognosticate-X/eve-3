"""System 3: Value-Weighted Library Learning and Submodular Compression.

Upgrades pattern mining and compression to:
1. First-order & higher-order AST Anti-Unification (Least General Generalization, LGG)
   with independent parameter slots ($0, $1, ...; single-int slot normalized to $k).
2. AST-level isomorphic subtree matching & rewriting (zero regex string replacement).
3. Pure corpus-driven mining (zero hardcoded seed_patterns).
4. CELF (Cost-Effective Lazy Forward) submodular greedy optimization with AST caching.

Benefit_w(L) = sum_i w_i * [ DL(P_i | empty) - DL(P_i | L) ]
L* = argmax_{L} [ Benefit_w(L) - gamma * |L| ]
"""

from collections import Counter
import heapq
import itertools
import logging
import math
from typing import Any, Dict, List, Optional, Set, Tuple

from eve3.dsl.ast import ASTNode, ApplyNode, ConstNode, IfElseNode, LambdaNode, VarNode
from eve3.dsl.interpreter import DSLParserError, SExprParser
from eve3.models import Diagnostics

logger = logging.getLogger(__name__)


def _is_hole_name(name: str) -> bool:
    """Return True if variable name is an anti-unification hole ($0, $1, ..., $k)."""
    if name == "$k":
        return True
    return len(name) >= 2 and name[0] == "$" and name[1:].isdigit()


def _collect_holes(node: ASTNode, seen: List[str]) -> None:
    """Collect distinct hole variable names in left-to-right AST traversal order."""
    if isinstance(node, VarNode) and _is_hole_name(node.name):
        if node.name not in seen:
            seen.append(node.name)
    elif isinstance(node, ApplyNode):
        for arg in node.args:
            _collect_holes(arg, seen)
    elif isinstance(node, LambdaNode):
        _collect_holes(node.body, seen)
    elif isinstance(node, IfElseNode):
        _collect_holes(node.condition, seen)
        _collect_holes(node.then_expr, seen)
        _collect_holes(node.else_expr, seen)


def _contains_free_var(node: ASTNode, var_name: str, bound: Optional[Set[str]] = None) -> bool:
    """Return True if `var_name` occurs free inside `node`."""
    bound_set = bound or set()
    if isinstance(node, VarNode):
        return node.name == var_name and var_name not in bound_set
    if isinstance(node, ApplyNode):
        return any(_contains_free_var(a, var_name, bound_set) for a in node.args)
    if isinstance(node, LambdaNode):
        return _contains_free_var(node.body, var_name, bound_set | set(node.arg_names))
    if isinstance(node, IfElseNode):
        return (
            _contains_free_var(node.condition, var_name, bound_set)
            or _contains_free_var(node.then_expr, var_name, bound_set)
            or _contains_free_var(node.else_expr, var_name, bound_set)
        )
    return False


def _rename_var_in_ast(node: ASTNode, mapping: Dict[str, str]) -> ASTNode:
    """Return a copy of `node` with variable names mapped according to `mapping`."""
    if isinstance(node, VarNode):
        return VarNode(mapping.get(node.name, node.name))
    if isinstance(node, ConstNode):
        return node
    if isinstance(node, ApplyNode):
        return ApplyNode(
            op_name=mapping.get(node.op_name, node.op_name),
            args=[_rename_var_in_ast(a, mapping) for a in node.args],
        )
    if isinstance(node, LambdaNode):
        new_args = [mapping.get(n, n) for n in node.arg_names]
        return LambdaNode(new_args, _rename_var_in_ast(node.body, mapping))
    if isinstance(node, IfElseNode):
        return IfElseNode(
            _rename_var_in_ast(node.condition, mapping),
            _rename_var_in_ast(node.then_expr, mapping),
            _rename_var_in_ast(node.else_expr, mapping),
        )
    return node


def _match_ast(
    pattern: ASTNode,
    target: ASTNode,
    bindings: Dict[str, ASTNode],
    alpha_map: Dict[str, str],
) -> bool:
    """Isomorphic AST matching supporting anti-unification holes and lambda alpha-equivalence."""
    if isinstance(pattern, VarNode):
        if _is_hole_name(pattern.name):
            if pattern.name in bindings:
                return bindings[pattern.name].to_canonical_sexpr() == target.to_canonical_sexpr()
            # Ensure target doesn't capture bound variables not in scope if trivial, bind directly
            bindings[pattern.name] = target
            return True
        if isinstance(target, VarNode):
            expected_name = alpha_map.get(pattern.name, pattern.name)
            return target.name == expected_name
        return False

    if isinstance(pattern, ConstNode):
        return (
            isinstance(target, ConstNode)
            and type(pattern.value) is type(target.value)
            and pattern.value == target.value
        )

    if isinstance(pattern, ApplyNode):
        if not isinstance(target, ApplyNode):
            return False
        expected_op = alpha_map.get(pattern.op_name, pattern.op_name)
        if target.op_name != expected_op or len(pattern.args) != len(target.args):
            return False
        return all(
            _match_ast(pa, ta, bindings, alpha_map)
            for pa, ta in zip(pattern.args, target.args)
        )

    if isinstance(pattern, LambdaNode):
        if not isinstance(target, LambdaNode) or len(pattern.arg_names) != len(target.arg_names):
            return False
        new_alpha = dict(alpha_map)
        for p_arg, t_arg in zip(pattern.arg_names, target.arg_names):
            new_alpha[p_arg] = t_arg
        return _match_ast(pattern.body, target.body, bindings, new_alpha)

    if isinstance(pattern, IfElseNode):
        if not isinstance(target, IfElseNode):
            return False
        return (
            _match_ast(pattern.condition, target.condition, bindings, alpha_map)
            and _match_ast(pattern.then_expr, target.then_expr, bindings, alpha_map)
            and _match_ast(pattern.else_expr, target.else_expr, bindings, alpha_map)
        )

    return False


def anti_unify_ast(
    t1: ASTNode,
    t2: ASTNode,
) -> Tuple[ASTNode, Dict[str, Tuple[ASTNode, ASTNode]]]:
    """Compute Least General Generalization (LGG) of two ASTs.

    Returns (lgg_ast, hole_substitutions) where each distinct difference pair
    (sub1, sub2) gets its own independent placeholder $0, $1, ...
    """
    pair_to_hole: Dict[Tuple[str, str], str] = {}
    hole_subs: Dict[str, Tuple[ASTNode, ASTNode]] = {}

    def _lgg(n1: ASTNode, n2: ASTNode) -> ASTNode:
        if isinstance(n1, ConstNode) and isinstance(n2, ConstNode):
            if type(n1.value) is type(n2.value) and n1.value == n2.value:
                return n1

        if isinstance(n1, VarNode) and isinstance(n2, VarNode):
            if n1.name == n2.name:
                return n1

        if isinstance(n1, ApplyNode) and isinstance(n2, ApplyNode):
            if n1.op_name == n2.op_name and len(n1.args) == len(n2.args):
                return ApplyNode(
                    n1.op_name,
                    [_lgg(a1, a2) for a1, a2 in zip(n1.args, n2.args)],
                )

        if isinstance(n1, LambdaNode) and isinstance(n2, LambdaNode):
            if len(n1.arg_names) == len(n2.arg_names):
                if n1.arg_names == n2.arg_names:
                    return LambdaNode(list(n1.arg_names), _lgg(n1.body, n2.body))
                # Alpha-align n2's parameter names to n1's parameter names
                align = dict(zip(n2.arg_names, n1.arg_names))
                aligned_body2 = _rename_var_in_ast(n2.body, align)
                return LambdaNode(list(n1.arg_names), _lgg(n1.body, aligned_body2))

        if isinstance(n1, IfElseNode) and isinstance(n2, IfElseNode):
            return IfElseNode(
                _lgg(n1.condition, n2.condition),
                _lgg(n1.then_expr, n2.then_expr),
                _lgg(n1.else_expr, n2.else_expr),
            )

        key = (n1.to_canonical_sexpr(), n2.to_canonical_sexpr())
        if key in pair_to_hole:
            return VarNode(pair_to_hole[key])
        hole_name = f"${len(pair_to_hole)}"
        pair_to_hole[key] = hole_name
        hole_subs[hole_name] = (n1, n2)
        return VarNode(hole_name)

    lgg_node = _lgg(t1, t2)
    return lgg_node, hole_subs


class CandidateAbstraction:
    """Represents a potential library operator extracted from verified programs."""

    def __init__(
        self,
        name: str,
        pattern: str,
        arity: int,
        cost: int,
        diagnostics: Optional[Diagnostics] = None,
        pattern_ast: Optional[ASTNode] = None,
    ):
        self.name = name
        self.pattern = pattern  # e.g. "(map (lambda (a) (+ a $k)) x)" or "(+ (* a $0) $1)"
        self.arity = arity
        self.cost = cost
        self.diagnostics = diagnostics if diagnostics is not None else Diagnostics()
        if pattern_ast is not None:
            self._pattern_ast: Optional[ASTNode] = pattern_ast
        else:
            try:
                self._pattern_ast = SExprParser.parse(pattern)
            except (DSLParserError, ValueError, TypeError, SyntaxError, KeyError, IndexError) as exc:
                self.diagnostics.record_swallowed_error("value_compressor.init.parse_pattern", exc)
                self._pattern_ast = None

        self.holes: List[str] = []
        self._has_free_x: bool = False
        if self._pattern_ast is not None:
            _collect_holes(self._pattern_ast, self.holes)
            self._has_free_x = _contains_free_var(self._pattern_ast, "x")

    def _rewrite_ast(self, node: ASTNode) -> Tuple[ASTNode, bool]:
        """Top-down AST-level isomorphic matching and rewriting."""
        if self._pattern_ast is None:
            return node, False

        bindings: Dict[str, ASTNode] = {}
        if _match_ast(self._pattern_ast, node, bindings, {}):
            # Rewrite matched subtree to (self.name arg0 arg1 ... [x])
            call_args: List[ASTNode] = []
            for hole in self.holes:
                bound_val = bindings[hole]
                # Recursively compress inside bound sub-arguments if applicable
                rewritten_arg, _ = self._rewrite_ast(bound_val)
                call_args.append(rewritten_arg)
            if self._has_free_x:
                call_args.append(VarNode("x"))
            return ApplyNode(self.name, call_args), True

        if isinstance(node, ApplyNode):
            changed = False
            new_args = []
            for arg in node.args:
                ra, c = self._rewrite_ast(arg)
                new_args.append(ra)
                changed = changed or c
            if changed:
                return ApplyNode(node.op_name, new_args), True
            return node, False

        if isinstance(node, LambdaNode):
            rb, c = self._rewrite_ast(node.body)
            if c:
                return LambdaNode(list(node.arg_names), rb), True
            return node, False

        if isinstance(node, IfElseNode):
            rc, c1 = self._rewrite_ast(node.condition)
            rt, c2 = self._rewrite_ast(node.then_expr)
            re_node, c3 = self._rewrite_ast(node.else_expr)
            if c1 or c2 or c3:
                return IfElseNode(rc, rt, re_node), True
            return node, False

        return node, False

    def apply_compression_ast(self, original_ast: ASTNode) -> Tuple[ASTNode, int]:
        """Apply AST-level rewriting directly on a pre-parsed ASTNode."""
        if self._pattern_ast is None:
            return original_ast, 0
        orig_dl = original_ast.description_length
        new_ast, changed = self._rewrite_ast(original_ast)
        if not changed:
            return original_ast, 0
        savings = max(0, orig_dl - new_ast.description_length)
        if savings <= 0:
            return original_ast, 0
        return new_ast, savings

    def apply_compression(self, code_str: str) -> Tuple[str, int]:
        """Replace occurrences of pattern in code_str at AST level and return DL savings."""
        try:
            original_ast = SExprParser.parse(code_str)
        except (DSLParserError, ValueError, TypeError, SyntaxError, KeyError, IndexError) as exc:
            self.diagnostics.record_swallowed_error("value_compressor.apply_compression.parse_orig", exc)
            logger.debug("Failed to parse original code in apply_compression: %s", exc)
            return code_str, 0

        new_ast, savings = self.apply_compression_ast(original_ast)
        if savings > 0:
            return new_ast.to_sexpr(), savings
        return code_str, 0

    def __repr__(self) -> str:
        return f"<Abstraction {self.name}: {self.pattern} (cost={self.cost})>"


class ValueCompressor:
    """Selects abstractions via AST Anti-Unification and CELF submodular greedy."""

    def __init__(self, gamma: float = 1.2, max_reuse_saturation: float = 20.0):
        self.gamma = gamma
        self.max_reuse_saturation = max_reuse_saturation
        self.diagnostics = Diagnostics()

    def calculate_program_weight(self, prog_meta: Dict[str, Any]) -> float:
        """Compute value weight: w_i = |{task_family}| * (1 + log(1 + min(reuse_count, max_reuse_saturation)))."""
        raw_reuse = float(prog_meta.get("reuse_count", 0))
        reuse = min(raw_reuse, self.max_reuse_saturation) if self.max_reuse_saturation is not None else raw_reuse
        task_diversity = 1.0
        if "task_family" in prog_meta and prog_meta["task_family"]:
            families = {f.strip() for f in prog_meta["task_family"].split(",") if f.strip()}
            task_diversity = float(max(1, len(families)))

        return task_diversity * (1.0 + math.log(1.0 + reuse))

    @staticmethod
    def _collect_subtrees(node: ASTNode) -> List[ASTNode]:
        """Collect all AST subtrees of depth >= 2."""
        subtrees: List[ASTNode] = []
        if node.depth >= 2:
            subtrees.append(node)
        if isinstance(node, ApplyNode):
            for arg in node.args:
                subtrees.extend(ValueCompressor._collect_subtrees(arg))
        elif isinstance(node, LambdaNode):
            subtrees.extend(ValueCompressor._collect_subtrees(node.body))
        elif isinstance(node, IfElseNode):
            subtrees.extend(ValueCompressor._collect_subtrees(node.condition))
            subtrees.extend(ValueCompressor._collect_subtrees(node.then_expr))
            subtrees.extend(ValueCompressor._collect_subtrees(node.else_expr))
        return subtrees

    @staticmethod
    def _count_concrete_nodes(node: ASTNode) -> int:
        """Count non-hole AST nodes."""
        if isinstance(node, VarNode):
            return 0 if _is_hole_name(node.name) else 1
        if isinstance(node, ConstNode):
            return 1
        if isinstance(node, ApplyNode):
            return 1 + sum(ValueCompressor._count_concrete_nodes(a) for a in node.args)
        if isinstance(node, LambdaNode):
            return 1 + len(node.arg_names) + ValueCompressor._count_concrete_nodes(node.body)
        if isinstance(node, IfElseNode):
            return (
                1
                + ValueCompressor._count_concrete_nodes(node.condition)
                + ValueCompressor._count_concrete_nodes(node.then_expr)
                + ValueCompressor._count_concrete_nodes(node.else_expr)
            )
        return 1

    def extract_candidate_abstractions(
        self,
        programs: List[Dict[str, Any]],
    ) -> List[CandidateAbstraction]:
        """Dynamically mine recurring patterns from ASTs via pairwise Anti-Unification (LGG).

        Completely corpus-driven (zero hardcoded seed_patterns). Supports:
        - Exact recurring subtrees (0 holes)
        - Single integer constant slot ($k)
        - Multi-slot independent constant/subtree parameters ($0, $1, ...)
        - Higher-order function / predicate slots (e.g. `(filter $0 x)`, `(map $0 x)`)
        """
        if not programs:
            return []

        parsed_programs: List[ASTNode] = []
        program_subtrees: List[List[ASTNode]] = []

        for p in programs:
            code = p.get("code", "")
            try:
                ast = SExprParser.parse(code)
                parsed_programs.append(ast)
                program_subtrees.append(self._collect_subtrees(ast))
            except (
                DSLParserError,
                AttributeError,
                NameError,
                ValueError,
                TypeError,
                SyntaxError,
                KeyError,
                IndexError,
            ) as exc:
                self.diagnostics.record_swallowed_error("value_compressor.extract_candidate_abstractions", exc)
                logger.warning("Swallowed %s in extract_candidate_abstractions: %s", type(exc).__name__, exc)
                continue

        if not parsed_programs:
            return []

        # Collect candidate pattern ASTs mapped by sexpr -> (pattern_ast, matching_program_indices)
        pattern_asts: Dict[str, ASTNode] = {}
        pattern_prog_hits: Dict[str, Set[int]] = {}

        def _record_pattern(pat_ast: ASTNode, prog_indices: Tuple[int, ...]) -> None:
            if pat_ast.depth < 2:
                return
            holes: List[str] = []
            _collect_holes(pat_ast, holes)
            concrete = self._count_concrete_nodes(pat_ast)
            if concrete < 2:
                return
            pat_str = pat_ast.to_sexpr()
            if pat_str not in pattern_asts:
                pattern_asts[pat_str] = pat_ast
                pattern_prog_hits[pat_str] = set()
            pattern_prog_hits[pat_str].update(prog_indices)

        # 1. Exact recurring subtrees across programs
        for idx, subtrees in enumerate(program_subtrees):
            for st in subtrees:
                _record_pattern(st, (idx,))

        # 2. Pairwise AST Anti-Unification (LGG) across distinct programs
        # Group subtrees by root head key (type + op_name + arity) for fast O(1) structural pairing
        by_head: Dict[Tuple[Any, ...], List[Tuple[int, ASTNode]]] = {}
        for idx, subtrees in enumerate(program_subtrees):
            seen_in_prog: Set[str] = set()
            for st in subtrees:
                sx = st.to_sexpr()
                if sx in seen_in_prog:
                    continue
                seen_in_prog.add(sx)
                if isinstance(st, ApplyNode):
                    head_key: Tuple[Any, ...] = ("Apply", st.op_name, len(st.args))
                elif isinstance(st, LambdaNode):
                    head_key = ("Lambda", len(st.arg_names))
                elif isinstance(st, IfElseNode):
                    head_key = ("IfElse",)
                else:
                    continue
                by_head.setdefault(head_key, []).append((idx, st))

        for bucket in by_head.values():
            # Cap per-bucket pairwise comparisons for large corpora while preserving diversity
            sample_bucket = bucket[:40]
            for (i1, st1), (i2, st2) in itertools.combinations(sample_bucket, 2):
                if i1 == i2:
                    continue
                lgg_node, hole_subs = anti_unify_ast(st1, st2)
                if isinstance(lgg_node, VarNode) and _is_hole_name(lgg_node.name):
                    continue
                # Normalize single integer-constant hole to $k for DSL / backward compatibility
                if len(hole_subs) == 1:
                    only_hole, (s1, s2) = next(iter(hole_subs.items()))
                    if (
                        isinstance(s1, ConstNode)
                        and isinstance(s2, ConstNode)
                        and isinstance(s1.value, int)
                        and isinstance(s2.value, int)
                        and not isinstance(s1.value, bool)
                        and not isinstance(s2.value, bool)
                    ):
                        lgg_node = _rename_var_in_ast(lgg_node, {only_hole: "$k"})
                _record_pattern(lgg_node, (i1, i2))

        candidates: List[CandidateAbstraction] = []
        op_idx = 1

        for pat_str, pat_ast in pattern_asts.items():
            if len(pattern_prog_hits[pat_str]) < 2:
                continue
            holes: List[str] = []
            _collect_holes(pat_ast, holes)
            has_x = _contains_free_var(pat_ast, "x")
            arity = len(holes) + (1 if has_x else 0)
            # Cost is the concrete AST complexity of the abstraction definition
            cost = max(2, pat_ast.description_length)
            name = f"op_dyn_{op_idx}"
            candidates.append(
                CandidateAbstraction(
                    name=name,
                    pattern=pat_str,
                    arity=max(1, arity),
                    cost=cost,
                    diagnostics=self.diagnostics,
                    pattern_ast=pat_ast,
                )
            )
            op_idx += 1

        return candidates

    def _parse_program_corpus(self, programs: List[Dict[str, Any]]) -> List[Optional[ASTNode]]:
        """Pre-parse program corpus once for cached AST evaluation."""
        parsed: List[Optional[ASTNode]] = []
        for p in programs:
            try:
                parsed.append(SExprParser.parse(p.get("code", "")))
            except (DSLParserError, ValueError, TypeError, SyntaxError, KeyError, IndexError) as exc:
                self.diagnostics.record_swallowed_error("value_compressor._parse_program_corpus", exc)
                parsed.append(None)
        return parsed

    def compute_weighted_benefit(
        self,
        selected_library: List[CandidateAbstraction],
        programs: List[Dict[str, Any]],
        weights: List[float],
        parsed_asts: Optional[List[Optional[ASTNode]]] = None,
    ) -> float:
        """Compute: sum_i w_i * [ DL(P_i | empty) - DL(P_i | L) ].

        Evaluates the library in descending order of pattern specificity/cost to guarantee
        order-independence and preserve maximal munch across sub-expressions.
        """
        if not selected_library or not programs:
            return 0.0

        asts = parsed_asts if parsed_asts is not None else self._parse_program_corpus(programs)

        # Canonical sort: larger/deeper/costlier patterns applied before smaller sub-patterns
        sorted_library = sorted(
            selected_library,
            key=lambda a: (a.cost, len(a.pattern)),
            reverse=True,
        )

        total_benefit = 0.0
        for orig_ast, w in zip(asts, weights):
            if orig_ast is None:
                continue
            current_ast = orig_ast
            total_savings = 0
            for ab in sorted_library:
                current_ast, savings = ab.apply_compression_ast(current_ast)
                total_savings += savings
            total_benefit += w * float(total_savings)

        return total_benefit

    def select_optimal_library(
        self,
        candidates: List[CandidateAbstraction],
        programs: List[Dict[str, Any]],
        use_celf: bool = True,
    ) -> List[CandidateAbstraction]:
        """Submodular optimization for L* = argmax (Benefit_w(L) - gamma * |L|).

        Uses CELF (Cost-Effective Lazy Forward) with pre-parsed AST caching by default,
        exploiting diminishing marginal returns to skip redundant recomputations.
        """
        if not candidates or not programs:
            return []

        weights = [self.calculate_program_weight(p) for p in programs]
        parsed_asts = self._parse_program_corpus(programs)

        if not use_celf:
            library: List[CandidateAbstraction] = []
            remaining = list(candidates)
            current_benefit = 0.0
            while remaining:
                best_abs = None
                best_gain = 0.0
                for a in remaining:
                    new_benefit = self.compute_weighted_benefit(
                        library + [a], programs, weights, parsed_asts=parsed_asts
                    )
                    gain = new_benefit - current_benefit - self.gamma * a.cost
                    if gain > best_gain:
                        best_gain = gain
                        best_abs = a
                if best_abs is None:
                    break
                library.append(best_abs)
                remaining.remove(best_abs)
                current_benefit += best_gain + self.gamma * best_abs.cost
            return library

        # CELF lazy greedy with max-heap: entries are (-marginal_gain, tie_break_idx, last_updated_iter, cand)
        heap: List[Tuple[float, int, int, CandidateAbstraction]] = []
        for idx, cand in enumerate(candidates):
            benefit = self.compute_weighted_benefit([cand], programs, weights, parsed_asts=parsed_asts)
            gain = benefit - self.gamma * cand.cost
            if gain > 0.0:
                heapq.heappush(heap, (-gain, idx, 0, cand))

        library = []
        current_benefit = 0.0

        while heap:
            neg_gain, idx, stamp, cand = heapq.heappop(heap)
            current_iter = len(library)

            if stamp == current_iter:
                # Upper bound is exact for current iteration -> guaranteed optimal by submodularity
                exact_gain = -neg_gain
                if exact_gain <= 0.0:
                    break
                library.append(cand)
                current_benefit += exact_gain + self.gamma * cand.cost
                continue

            # Recompute exact marginal gain for this candidate against current library
            new_benefit = self.compute_weighted_benefit(
                library + [cand], programs, weights, parsed_asts=parsed_asts
            )
            exact_gain = new_benefit - current_benefit - self.gamma * cand.cost
            if exact_gain > 0.0:
                heapq.heappush(heap, (-exact_gain, idx, current_iter, cand))

        return library
