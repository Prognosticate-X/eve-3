"""System 1: Hypothesis Generator (Intuition Engine).

Combines local LLM generation (via Apple Silicon MLX, optional LoRA adapter)
with non-benchmark Few-Shot prompting (`prompts/fewshot.json`) and a
Sandbox-Guided Error-Feedback Repair Loop, plus an enumerative / template
baseline for zero-dependency local testing.
"""

import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from eve3.config import EveConfig
from eve3.dsl.interpreter import DSLParserError, ExecutionTimeoutError, SExprParser
from eve3.models import CandidateProgram, CandidateStatus, Diagnostics
from eve3.system1_proposer.sandbox import ProgramSandbox

logger = logging.getLogger(__name__)

_BASE_HEURISTIC_TEMPLATES: List[Tuple[int, str]] = [
    # Identity and simple lists
    (1, "x"),
    (2, "(reverse x)"),
    (3, "(tail x)"),
    # Mapping transformations
    (4, "(map (lambda (a) (+ a 1)) x)"),
    (5, "(map (lambda (a) (+ a 2)) x)"),
    (6, "(map (lambda (a) (- a 1)) x)"),
    (7, "(map (lambda (a) (* a 2)) x)"),
    (8, "(map (lambda (a) (* a a)) x)"),
    (9, "(map (lambda (a) (inc a)) x)"),
    (10, "(map (lambda (a) (dec a)) x)"),
    (11, "(map (lambda (a) (neg a)) x)"),
    # Filtering
    (12, "(filter (lambda (a) (is_even a)) x)"),
    (13, "(filter (lambda (a) (is_odd a)) x)"),
    (14, "(filter (lambda (a) (gt a 0)) x)"),
    (15, "(filter (lambda (a) (gt a 2)) x)"),
    (16, "(filter (lambda (a) (gt a 3)) x)"),
    (17, "(filter (lambda (a) (lt a 5)) x)"),
    # Aggregation & Reductions
    (18, "(sum x)"),
    (19, "(length x)"),
    (20, "(head x)"),
    (21, "(fold (lambda (acc item) (+ acc item)) 0 x)"),
    (22, "(fold (lambda (acc item) (+ acc 1)) 0 x)"),
    (23, "(fold (lambda (acc item) (* acc item)) 1 x)"),
    # Chained transformations
    (24, "(reverse (map (lambda (a) (* a 2)) x))"),
    (25, "(map (lambda (a) (* a 2)) (reverse x))"),
    (26, "(filter (lambda (a) (is_even a)) (map (lambda (a) (+ a 1)) x))"),
    (27, "(sum (filter (lambda (a) (is_even a)) x))"),
]


class HypothesisGenerator:
    """Proposes candidate programs in the DSL satisfying observed I/O pairs."""

    _MLX_MODEL_CACHE: Dict[Tuple[str, Optional[str]], Tuple[Any, Any]] = {}

    def __init__(
        self,
        config: Optional[EveConfig] = None,
        fewshot_path: Optional[Path] = None,
        adapter_path: Optional[str] = None,
        llm_backend: Optional[Callable[[str, int], str]] = None,
    ):
        self.config = config or EveConfig()
        self.sandbox = ProgramSandbox(
            timeout_per_exec=self.config.sandbox_timeout_seconds,
            max_ast_depth=self.config.max_ast_depth,
            step_budget=self.config.sandbox_step_budget,
            max_output_size=self.config.sandbox_max_output_size,
            max_integer_bits=self.config.sandbox_max_integer_bits,
            max_recursion_depth=self.config.sandbox_max_recursion_depth,
        )
        self.diagnostics = self.sandbox.diagnostics
        self._mlx_model = None
        self._mlx_tokenizer = None
        self.adapter_path: Optional[str] = adapter_path
        self._llm_backend = llm_backend
        self._fewshot_data = self._load_fewshot_config(fewshot_path)

    def _load_fewshot_config(self, fewshot_path: Optional[Path] = None) -> Dict[str, Any]:
        """Load non-benchmark few-shot prompt definition from `prompts/fewshot.json`."""
        candidate_paths: List[Path] = []
        if fewshot_path is not None:
            candidate_paths.append(Path(fewshot_path))
        repo_root = Path(__file__).resolve().parents[2]
        candidate_paths.append(repo_root / "prompts" / "fewshot.json")
        candidate_paths.append(Path(self.config.workspace_root) / "prompts" / "fewshot.json")

        for path in candidate_paths:
            if path.is_file():
                try:
                    return json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    self.diagnostics.record_swallowed_error("generator._load_fewshot_config", exc)
                    logger.warning("Failed to load fewshot config %s: %s", path, exc)
        return {}

    def set_adapter_path(self, adapter_path: Optional[str]) -> None:
        """Attach or swap a trained MLX LoRA adapter directory for subsequent inference."""
        if adapter_path != self.adapter_path:
            self.adapter_path = adapter_path
            self._mlx_model = None
            self._mlx_tokenizer = None

    def build_prompt(
        self,
        examples: List[Tuple[Any, Any]],
        library_primitives: Optional[List[str]] = None,
        crystallized_operators: Optional[List[Dict[str, Any]]] = None,
        num_candidates: Optional[int] = None,
        include_fewshot: bool = True,
    ) -> str:
        """Construct Few-Shot prompt for local LLM using `prompts/fewshot.json`."""
        k = num_candidates if num_candidates is not None else self.config.max_hypotheses_per_round
        default_prims = self._fewshot_data.get(
            "valid_identifiers",
            [
                "x", "map", "filter", "fold", "head", "tail", "cons", "concat",
                "reverse", "sum", "length", "+", "-", "*", "inc", "dec", "neg",
                "is_even", "is_odd", "gt", "lt", "eq",
            ],
        )
        prims = list(library_primitives or default_prims)
        if crystallized_operators:
            for op in crystallized_operators:
                prims.append(f"{op['operator_name']}(arity={op['arity']})")

        rules = self._fewshot_data.get(
            "syntax_rules",
            [
                "Expressions must be valid Lisp S-expressions: (op arg1 arg2 ...), (lambda (a) body), (if c t e).",
                "Input variable is always named 'x'.",
                "Return only valid DSL expressions, one per line.",
            ],
        )
        rules_block = "\n".join(f"- {r}" for r in rules)

        fewshot_block = ""
        if include_fewshot and self._fewshot_data.get("fewshot_tasks"):
            fs_lines: List[str] = ["Few-Shot Reference Examples (Non-Benchmark):"]
            for task in self._fewshot_data["fewshot_tasks"]:
                task_ex = "; ".join(
                    f"Input: {e['input']} -> Output: {e['output']}" for e in task.get("examples", [])
                )
                fs_lines.append(f"  Examples: {task_ex}")
                fs_lines.append(f"  Program:  {task['reference_program']}")
            fewshot_block = "\n".join(fs_lines) + "\n\n"

        ex_str = "\n".join([f"Input: {inp} -> Output: {out}" for inp, out in examples])

        prompt = (
            "You are an expert neurosymbolic program synthesizer for EVE-3.\n"
            f"Valid DSL identifiers (whitelist): {', '.join(prims)}\n"
            "Syntax Rules:\n"
            f"{rules_block}\n\n"
            f"{fewshot_block}"
            f"Target Task — generate {k} distinct valid DSL programs that transform 'x' to the output.\n"
            "Return only raw S-expression candidates, one per line:\n\n"
            f"Examples:\n{ex_str}\n\n"
            "Candidates:\n"
        )
        return prompt

    def build_repair_prompt(
        self,
        examples: List[Tuple[Any, Any]],
        error_feedbacks: List[Dict[str, str]],
        library_primitives: Optional[List[str]] = None,
        crystallized_operators: Optional[List[Dict[str, Any]]] = None,
        num_candidates: Optional[int] = None,
        repair_round: int = 1,
    ) -> str:
        """Construct a sandbox-guided error-feedback repair prompt."""
        base_prompt = self.build_prompt(
            examples=examples,
            library_primitives=library_primitives,
            crystallized_operators=crystallized_operators,
            num_candidates=num_candidates,
            include_fewshot=True,
        )
        fb_lines = [f"Previous Round Failures to Fix (Repair Round {repair_round}):"]
        for fb in error_feedbacks[:6]:
            fb_lines.append(
                f"- Candidate `{fb['code']}` failed with [{fb['category']}]: {fb['detail']}"
            )
        fb_lines.append(
            "Fix the syntax, runtime type/name errors, or wrong outputs above. "
            "Output ONLY corrected valid DSL S-expressions, one per line:\n"
        )
        return base_prompt + "\n" + "\n".join(fb_lines)

    def _evaluate_candidates_with_accounting(
        self,
        tagged_candidates: List[Tuple[str, str]],
        examples: List[Tuple[Any, Any]],
        round_idx: int,
    ) -> Tuple[List[CandidateProgram], List[Dict[str, str]], Dict[str, int]]:
        """Evaluate raw candidates in sandbox with closed 4-bucket accounting."""
        passed_programs: List[CandidateProgram] = []
        error_feedbacks: List[Dict[str, str]] = []
        seen_canonical = set()

        syntax_invalid = 0
        exec_error = 0
        wrong_output = 0
        passed = 0

        for raw_code, source_detail in tagged_candidates:
            # 1. Syntax / AST depth check
            try:
                ast_node = SExprParser.parse(raw_code)
                if ast_node.depth > self.sandbox.max_ast_depth:
                    raise DSLParserError(
                        f"AST depth {ast_node.depth} exceeds max_ast_depth={self.sandbox.max_ast_depth}"
                    )
            except (DSLParserError, ValueError, SyntaxError) as exc:
                syntax_invalid += 1
                self.diagnostics.record_sandbox_rejection(exc)
                error_feedbacks.append(
                    {"code": raw_code, "category": "syntax_invalid", "detail": f"{type(exc).__name__}: {exc}"}
                )
                continue

            # 2. Execution & visible example verification
            cand = CandidateProgram(
                code_str=raw_code,
                ast=ast_node,
                created_by="llm",
                source_detail=source_detail,
            )
            had_exec_err = False
            had_wrong_out = False

            for inp, expected_out in examples:
                try:
                    actual_out = self.sandbox.interpreter.run(
                        ast_node,
                        inp,
                        timeout_seconds=self.sandbox.timeout,
                        step_budget=self.sandbox.step_budget,
                        max_depth=self.sandbox.max_ast_depth,
                        max_output_size=self.sandbox.max_output_size,
                        max_integer_bits=self.sandbox.max_integer_bits,
                        max_recursion_depth=self.sandbox.max_recursion_depth,
                    )
                except (
                    ExecutionTimeoutError,
                    DSLParserError,
                    TypeError,
                    NameError,
                    ValueError,
                    ZeroDivisionError,
                    IndexError,
                    KeyError,
                    AttributeError,
                    RuntimeError,
                    ArithmeticError,
                    RecursionError,
                ) as exc:
                    exec_error += 1
                    had_exec_err = True
                    self.diagnostics.record_sandbox_rejection(exc)
                    error_feedbacks.append(
                        {
                            "code": raw_code,
                            "category": "exec_error",
                            "detail": f"{type(exc).__name__} on input {inp!r}: {exc}",
                        }
                    )
                    break

                if actual_out != expected_out or type(actual_out) is not type(expected_out):
                    wrong_output += 1
                    had_wrong_out = True
                    error_feedbacks.append(
                        {
                            "code": raw_code,
                            "category": "wrong_output",
                            "detail": f"On input {inp!r}, expected {expected_out!r} but got {actual_out!r}",
                        }
                    )
                    break

            if not had_exec_err and not had_wrong_out:
                passed += 1
                cand.status = CandidateStatus.CONSISTENT
                if cand.canonical_code not in seen_canonical:
                    seen_canonical.add(cand.canonical_code)
                    passed_programs.append(cand)

        total = syntax_invalid + exec_error + wrong_output + passed
        syntax_valid = total - syntax_invalid
        self.diagnostics.record_llm_candidate_stats(
            raw=total,
            syntax_valid=syntax_valid,
            sandbox_passed=passed,
        )
        self.diagnostics.record_llm_round_accounting(
            round_idx=round_idx,
            syntax_invalid=syntax_invalid,
            exec_error=exec_error,
            wrong_output=wrong_output,
            passed=passed,
        )

        accounting = {
            "round": round_idx,
            "syntax_invalid": syntax_invalid,
            "exec_error": exec_error,
            "wrong_output": wrong_output,
            "passed": passed,
            "total": total,
        }
        return passed_programs, error_feedbacks, accounting

    def generate_hypotheses(
        self,
        examples: List[Tuple[Any, Any]],
        library_primitives: Optional[List[str]] = None,
        crystallized_operators: Optional[List[Dict[str, Any]]] = None,
        max_candidates: int = 10,
    ) -> List[CandidateProgram]:
        """Generate verified candidates that pass all current examples according to proposer_mode."""
        mode = self.config.proposer_mode

        if mode == "generic_enumeration":
            return []

        if mode in ("llm_only", "llm_plus_enumeration"):
            if self._llm_backend is None and not self._can_use_mlx():
                raise RuntimeError(
                    f"proposer_mode={mode!r} requires MLX-LM, but mlx / mlx_lm is not available"
                )
            if crystallized_operators:
                self.sandbox.register_crystallized_operators(crystallized_operators)

            try:
                return self._generate_and_repair_llm(
                    examples, library_primitives, crystallized_operators, max_candidates
                )
            except (RuntimeError, ValueError, TypeError, AttributeError, OSError, KeyError, ImportError) as exc:
                self.diagnostics.record_swallowed_error("generator._generate_raw_proposals", exc)
                if mode == "llm_only":
                    raise RuntimeError(f"LLM generation failed in llm_only mode: {exc}") from exc
                logger.warning("MLX generation failed in %s (%s: %s)", mode, type(exc).__name__, exc)
                return []

        # mode == "leaky_templates" (retained only as control baseline)
        tagged_templates = self._heuristic_synthesizer_provenance(
            examples, library_primitives, crystallized_operators, max_candidates
        )
        return self.sandbox.filter_valid_candidates(tagged_templates, examples, created_by="heuristic")

    def _generate_and_repair_llm(
        self,
        examples: List[Tuple[Any, Any]],
        library_primitives: Optional[List[str]],
        crystallized_operators: Optional[List[Dict[str, Any]]],
        max_candidates: int,
    ) -> List[CandidateProgram]:
        """Run initial Few-Shot LLM sampling followed by up to `llm_max_repair_rounds` error-feedback repairs."""
        initial_prompt = self.build_prompt(
            examples=examples,
            library_primitives=library_primitives,
            crystallized_operators=crystallized_operators,
            num_candidates=max_candidates,
            include_fewshot=True,
        )
        raw_response = self._invoke_llm_text(initial_prompt, max_candidates)
        call_idx = self.diagnostics.llm_calls
        extracted = self._extract_candidate_lines(raw_response, max_candidates)
        tagged = [(code, f"llm:call={call_idx}:round=0:line={i}") for i, code in enumerate(extracted, 1)]

        passed_all: List[CandidateProgram] = []
        seen_canonical = set()

        round_passed, error_feedbacks, _ = self._evaluate_candidates_with_accounting(
            tagged, examples, round_idx=0
        )
        for cand in round_passed:
            if cand.canonical_code not in seen_canonical:
                seen_canonical.add(cand.canonical_code)
                passed_all.append(cand)

        max_repair = max(0, int(getattr(self.config, "llm_max_repair_rounds", 2)))
        for repair_round in range(1, max_repair + 1):
            if len(passed_all) >= max_candidates or not error_feedbacks:
                break
            needed = max(1, max_candidates - len(passed_all))
            repair_prompt = self.build_repair_prompt(
                examples=examples,
                error_feedbacks=error_feedbacks,
                library_primitives=library_primitives,
                crystallized_operators=crystallized_operators,
                num_candidates=needed,
                repair_round=repair_round,
            )
            repair_response = self._invoke_llm_text(repair_prompt, needed)
            r_call_idx = self.diagnostics.llm_calls
            r_extracted = self._extract_candidate_lines(repair_response, needed)
            r_tagged = [
                (code, f"llm:call={r_call_idx}:round={repair_round}:line={i}")
                for i, code in enumerate(r_extracted, 1)
            ]
            r_passed, error_feedbacks, _ = self._evaluate_candidates_with_accounting(
                r_tagged, examples, round_idx=repair_round
            )
            for cand in r_passed:
                if cand.canonical_code not in seen_canonical and len(passed_all) < max_candidates:
                    seen_canonical.add(cand.canonical_code)
                    passed_all.append(cand)

        return passed_all[:max_candidates]

    def _generate_raw_proposals(
        self,
        examples: List[Tuple[Any, Any]],
        library_primitives: Optional[List[str]] = None,
        crystallized_operators: Optional[List[Dict[str, Any]]] = None,
        max_candidates: int = 10,
    ) -> List[str]:
        """Generate raw S-expression proposal strings."""
        mode = self.config.proposer_mode
        if mode == "generic_enumeration":
            return []
        if mode in ("llm_only", "llm_plus_enumeration"):
            if self._llm_backend is None and not self._can_use_mlx():
                raise RuntimeError(f"proposer_mode={mode!r} requires MLX-LM")
            return self._generate_with_mlx(
                examples, library_primitives, crystallized_operators, max_candidates
            )
        return self._heuristic_synthesizer(
            examples, library_primitives, crystallized_operators, max_candidates
        )

    def _can_use_mlx(self) -> bool:
        try:
            import mlx.core  # noqa: F401
            import mlx_lm  # noqa: F401
            return True
        except ImportError:
            return False

    def _ensure_mlx_loaded(self) -> None:
        import mlx_lm

        cache_key = (self.config.model_name, self.adapter_path)
        if self._mlx_model is None:
            cached = self._MLX_MODEL_CACHE.get(cache_key)
            if cached is not None:
                self._mlx_model, self._mlx_tokenizer = cached
            else:
                if self.adapter_path:
                    self._mlx_model, self._mlx_tokenizer = mlx_lm.load(
                        self.config.model_name,
                        adapter_path=self.adapter_path,
                    )
                else:
                    self._mlx_model, self._mlx_tokenizer = mlx_lm.load(self.config.model_name)
                self._MLX_MODEL_CACHE[cache_key] = (self._mlx_model, self._mlx_tokenizer)

    def _invoke_llm_text(self, prompt: str, max_candidates: int) -> str:
        """Invoke either an injected backend (for testing) or local MLX-LM."""
        self.diagnostics.record_llm_call()
        t0 = time.perf_counter()

        if self._llm_backend is not None:
            response = self._llm_backend(prompt, max_candidates)
            self.diagnostics.record_llm_latency((time.perf_counter() - t0) * 1000.0)
            return response

        import mlx_lm
        from mlx_lm.sample_utils import make_sampler

        self._ensure_mlx_loaded()
        formatted_prompt = prompt
        if hasattr(self._mlx_tokenizer, "apply_chat_template"):
            try:
                chat_str = self._mlx_tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if isinstance(chat_str, str) and chat_str:
                    formatted_prompt = chat_str
            except (TypeError, ValueError, AttributeError, KeyError) as exc:
                self.diagnostics.record_swallowed_error("generator.apply_chat_template", exc)
                logger.debug("Chat template formatting fallback: %s", exc)

        sampler = make_sampler(temp=float(self.config.generation_temperature))
        response = mlx_lm.generate(
            self._mlx_model,
            self._mlx_tokenizer,
            prompt=formatted_prompt,
            sampler=sampler,
            max_tokens=256,
        )
        self.diagnostics.record_llm_latency((time.perf_counter() - t0) * 1000.0)
        return response

    @staticmethod
    def _extract_candidate_lines(response: str, max_candidates: int) -> List[str]:
        lines: List[str] = []
        for raw_line in response.split("\n"):
            s = raw_line.strip()
            if not s or s.startswith("```"):
                continue
            # Strip optional leading numbering such as "1. " or "- " and wrapping backticks
            s = re.sub(r"^(?:\d+[\.\)]\s*|[-*]\s*)", "", s).strip()
            if s.startswith("`") and s.endswith("`") and len(s) > 2:
                s = s[1:-1].strip()
            if s.startswith("(") or s == "x":
                lines.append(s)
        return lines[:max_candidates]

    def _generate_with_mlx_provenance(
        self,
        examples: List[Tuple[Any, Any]],
        library_primitives: Optional[List[str]],
        crystallized_operators: Optional[List[Dict[str, Any]]],
        max_candidates: int,
    ) -> List[Tuple[str, str]]:
        """Generate candidate programs using MLX with sampler API and provenance tags."""
        prompt = self.build_prompt(
            examples,
            library_primitives,
            crystallized_operators,
            num_candidates=max_candidates,
        )
        response = self._invoke_llm_text(prompt, max_candidates)
        call_idx = self.diagnostics.llm_calls
        extracted = self._extract_candidate_lines(response, max_candidates)
        return [(code, f"llm:call={call_idx}:line={i}") for i, code in enumerate(extracted, 1)]

    def _generate_with_mlx(
        self,
        examples: List[Tuple[Any, Any]],
        library_primitives: Optional[List[str]],
        crystallized_operators: Optional[List[Dict[str, Any]]],
        max_candidates: int,
    ) -> List[str]:
        """Generate candidate programs using MLX."""
        tagged = self._generate_with_mlx_provenance(
            examples, library_primitives, crystallized_operators, max_candidates
        )
        return [code for code, _ in tagged]

    def _heuristic_synthesizer_provenance(
        self,
        examples: List[Tuple[Any, Any]],
        library_primitives: Optional[List[str]] = None,
        crystallized_operators: Optional[List[Dict[str, Any]]] = None,
        max_candidates: int = 10,
    ) -> List[Tuple[str, str]]:
        """Built-in heuristic generator returning (code_str, source_detail) pairs."""
        if not examples:
            return []

        templates: List[Tuple[str, str]] = [
            (code, f"template:#{idx}") for idx, code in _BASE_HEURISTIC_TEMPLATES
        ]

        # Dynamically inject learned crystallized operators into candidate templates
        if crystallized_operators:
            max_ops = getattr(self.config, "max_active_library_operators", 8)
            for op in crystallized_operators[:max_ops]:
                op_name = op.get("operator_name")
                arity = op.get("arity", 1)
                if arity == 1:
                    templates.insert(0, (f"({op_name} x)", f"template:crystallized:{op_name}"))
                elif arity == 2:
                    for k in (1, 2, 0, -1):
                        templates.insert(0, (f"({op_name} {k} x)", f"template:crystallized:{op_name}"))

        # Inject custom library primitives if supplied
        if library_primitives:
            for prim in library_primitives:
                templates.append((f"({prim} x)", f"template:primitive:{prim}"))

        return templates[: max_candidates * 3]

    def _heuristic_synthesizer(
        self,
        examples: List[Tuple[Any, Any]],
        library_primitives: Optional[List[str]] = None,
        crystallized_operators: Optional[List[Dict[str, Any]]] = None,
        max_candidates: int = 10,
    ) -> List[str]:
        """Built-in heuristic generator for common transformations and learned operators."""
        tagged = self._heuristic_synthesizer_provenance(
            examples, library_primitives, crystallized_operators, max_candidates
        )
        return [code for code, _ in tagged]
