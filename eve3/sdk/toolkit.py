"""Unified EVE-3 Agent Toolkit facade (Single Core, Multi-Adapter).

Exposes 5 high-cohesion neurosymbolic tools usable directly from any Python Agent
framework (OpenAI / Gemini / Anthropic / LangGraph / custom loops) or wrapped by
the MCP server adapter (`eve3/adapters/mcp_server.py`).
"""

from __future__ import annotations

import ast
import hashlib
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Type

from pydantic import BaseModel, ValidationError

from eve3.config import EveConfig
from eve3.domains.python_pure import (
    distinguish_python_candidates,
    extract_function_signature,
    verify_python_candidate,
)
from eve3.sdk.schemas import (
    CrystallizeRequest,
    CrystallizeResponse,
    CrystallizedItem,
    DistinguishProbeItem,
    DistinguishRequest,
    DistinguishResponse,
    RecallRequest,
    RecallResponse,
    RecalledItem,
    SynthesizeRequest,
    SynthesizeResponse,
    VerifyFailure,
    VerifyRequest,
    VerifyResponse,
)
from eve3.system1_proposer.process_sandbox import ProcessSandbox, validate_python_pure_ast
from eve3.system1_proposer.sandbox import CandidateProgram, ProgramSandbox
from eve3.system2_falsifier.bayesian_prober import BayesianProber
from eve3.system2_falsifier.smt_distinguisher import SMTDistinguisher
from eve3.system3_crystallizer.library import KnowledgeLibrary
from eve3.system3_crystallizer.value_compressor import ValueCompressor


TOOL_REGISTRY: List[Tuple[str, str, Type[BaseModel]]] = [
    (
        "eve3_verify",
        "Safely execute and verify a candidate function (python_pure or dsl) against input/output examples in a hard-isolated subprocess sandbox. Returns structured pass/fail counts, failing examples, and error feedback for repair.",
        VerifyRequest,
    ),
    (
        "eve3_distinguish",
        "Given 2+ candidate implementations and known examples, synthesize the highest Bayesian Information Gain boundary input (probe) that distinguishes them. Use this to disambiguate user intent with a single minimal concrete question or to differentially test competing implementations.",
        DistinguishRequest,
    ),
    (
        "eve3_synthesize",
        "Synthesize a verified program from input/output examples using EVE-3's search + active falsification loop (currently supports 'dsl'). Returns the best candidate(s) and any remaining distinguishing probe if ambiguous.",
        SynthesizeRequest,
    ),
    (
        "eve3_crystallize",
        "Extract and persist verified reusable patterns/abstractions into the local SQLite knowledge library (uses AST Anti-Unification + CELF for DSL; AST-deduplicated pattern storage for python_pure).",
        CrystallizeRequest,
    ),
    (
        "eve3_recall",
        "Retrieve previously crystallized reusable operators and verified Python patterns from the SQLite knowledge library by keyword, signature, or task family.",
        RecallRequest,
    ),
]


def _resolve_default_db_path(db_path: Optional[Path | str] = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env_db = os.environ.get("EVE3_DB_PATH")
    if env_db:
        return Path(env_db)
    return Path.home() / ".eve3" / "library.db"


def _tokenize_query(text: str) -> List[str]:
    return [tok for tok in re.split(r"[^a-zA-Z0-9_]+", (text or "").lower()) if tok]


class EveToolkit:
    """Framework-agnostic facade exposing EVE-3's 5 core verification & memory tools."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        default_timeout: float = 3.0,
        config: Optional[EveConfig] = None,
    ):
        self.db_path = _resolve_default_db_path(db_path)
        self.default_timeout = float(default_timeout)
        self.config = config or EveConfig(
            db_path=self.db_path,
            proposer_mode="generic_enumeration",
            use_oe_enumerator=True,
            oe_timeout_seconds=min(self.default_timeout, 2.0),
        )
        self.library = KnowledgeLibrary(self.db_path)
        self.compressor = ValueCompressor(gamma=self.config.library_size_penalty_gamma)
        self.smt = SMTDistinguisher()
        self.prober = BayesianProber()

    # ------------------------------------------------------------------
    # Tool Schema Export & Generic Dispatch
    # ------------------------------------------------------------------

    def get_tool_specs(self) -> List[Dict[str, Any]]:
        """Return canonical JSON-Schema specs for all 5 tools."""
        specs: List[Dict[str, Any]] = []
        for name, description, model_cls in TOOL_REGISTRY:
            schema = model_cls.model_json_schema()
            specs.append(
                {
                    "name": name,
                    "description": description,
                    "parameters": schema,
                }
            )
        return specs

    def to_openai_tools(self) -> List[Dict[str, Any]]:
        """Export tool definitions in OpenAI / Gemini function-calling format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": spec["name"],
                    "description": spec["description"],
                    "parameters": spec["parameters"],
                },
            }
            for spec in self.get_tool_specs()
        ]

    def to_anthropic_tools(self) -> List[Dict[str, Any]]:
        """Export tool definitions in Anthropic tool-use format."""
        return [
            {
                "name": spec["name"],
                "description": spec["description"],
                "input_schema": spec["parameters"],
            }
            for spec in self.get_tool_specs()
        ]

    def dispatch(self, tool_name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Validate arguments and invoke a tool by name, returning a JSON-serializable dict."""
        args = dict(arguments or {})
        handlers = {
            "eve3_verify": (VerifyRequest, self.verify),
            "eve3_distinguish": (DistinguishRequest, self.distinguish),
            "eve3_synthesize": (SynthesizeRequest, self.synthesize),
            "eve3_crystallize": (CrystallizeRequest, self.crystallize),
            "eve3_recall": (RecallRequest, self.recall),
        }
        entry = handlers.get(tool_name)
        if entry is None:
            return {
                "ok": False,
                "error_type": "UnknownToolError",
                "error_message": f"Unknown tool {tool_name!r}. Valid tools: {sorted(handlers.keys())}",
            }
        req_cls, fn = entry
        try:
            req = req_cls.model_validate(args)
            resp = fn(req)
            return resp.model_dump()
        except ValidationError as exc:
            return {
                "ok": False,
                "error_type": "ValidationError",
                "error_message": str(exc),
            }
        except (
            ValueError,
            TypeError,
            RuntimeError,
            SyntaxError,
            KeyError,
            IndexError,
            AttributeError,
            OSError,
            ArithmeticError,
            LookupError,
        ) as exc:
            return {
                "ok": False,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }

    # ------------------------------------------------------------------
    # Tool 1: eve3_verify
    # ------------------------------------------------------------------

    def verify(self, req: VerifyRequest) -> VerifyResponse:
        examples = [(ex.input, ex.output) for ex in req.examples]
        if req.domain == "python_pure":
            res = verify_python_candidate(
                req.code, examples, timeout_seconds=req.timeout_seconds
            )
            return VerifyResponse(
                ok=res["ok"],
                passed=res["passed"],
                domain=req.domain,
                passed_count=res["passed_count"],
                total_count=res["total_count"],
                pass_rate=res["pass_rate"],
                error_type=res["error_type"],
                error_message=res["error_message"],
                failures=[VerifyFailure(**f) for f in res["failures"]],
                elapsed_ms=res["elapsed_ms"],
            )

        # DSL mode using hard-isolated ProcessSandbox
        sandbox = ProcessSandbox(timeout_seconds=req.timeout_seconds)
        batch = sandbox.run_batch(
            req.code,
            [ex[0] for ex in examples],
            mode="dsl",
            timeout_seconds=req.timeout_seconds,
        )
        if not batch.ok:
            return VerifyResponse(
                ok=False,
                passed=False,
                domain=req.domain,
                passed_count=0,
                total_count=len(examples),
                pass_rate=0.0,
                error_type=batch.error_type,
                error_message=batch.error_message,
                elapsed_ms=batch.elapsed_ms,
            )

        passed_count = 0
        failures: List[VerifyFailure] = []
        for (inp, expected), item in zip(examples, batch.items):
            if item.ok and item.output == expected:
                passed_count += 1
            else:
                failures.append(
                    VerifyFailure(
                        input=inp,
                        expected=expected,
                        actual=item.output if item.ok else None,
                        error_type=item.error_type,
                        error_message=item.error_message,
                    )
                )
        total = len(examples)
        return VerifyResponse(
            ok=True,
            passed=passed_count == total,
            domain=req.domain,
            passed_count=passed_count,
            total_count=total,
            pass_rate=(passed_count / total) if total > 0 else 1.0,
            failures=failures,
            elapsed_ms=batch.elapsed_ms,
        )

    # ------------------------------------------------------------------
    # Tool 2: eve3_distinguish
    # ------------------------------------------------------------------

    def distinguish(self, req: DistinguishRequest) -> DistinguishResponse:
        examples = [(ex.input, ex.output) for ex in req.examples]
        if req.domain == "python_pure":
            res = distinguish_python_candidates(
                candidates=req.candidates,
                examples=examples,
                input_types=req.input_types,
                max_probes=req.max_probes,
                timeout_seconds=req.timeout_seconds,
            )
            return DistinguishResponse(
                status=res["status"],
                domain=req.domain,
                best_probe_input=res["best_probe_input"],
                candidate_outputs=res["candidate_outputs"],
                information_gain=res["information_gain"],
                distinguishes_count=res["distinguishes_count"],
                surviving_indices=res["surviving_indices"],
                rejected_candidates=res["rejected_candidates"],
                summary=res["summary"],
                top_probes=[DistinguishProbeItem(**p) for p in res["top_probes"]],
                probes_evaluated=res["probes_evaluated"],
                elapsed_ms=res["elapsed_ms"],
            )

        # DSL mode using SMTDistinguisher + BayesianProber
        t0 = time.perf_counter()
        dsl_sandbox = ProgramSandbox(timeout_per_exec=min(req.timeout_seconds, 0.5))
        if self.library is not None:
            dsl_sandbox.register_crystallized_operators(self.library.get_crystallized_operators())

        surviving: List[Tuple[int, CandidateProgram]] = []
        rejected: Dict[str, str] = {}
        for idx, code in enumerate(req.candidates):
            try:
                filtered = dsl_sandbox.filter_valid_candidates([code], examples, created_by="agent")
            except (
                ValueError,
                TypeError,
                SyntaxError,
                RuntimeError,
                NameError,
                AttributeError,
                KeyError,
                IndexError,
                ArithmeticError,
                LookupError,
            ) as exc:
                rejected[f"candidate_{idx}"] = f"{type(exc).__name__}: {exc}"
                continue
            if filtered:
                surviving.append((idx, filtered[0]))
            else:
                rejected[f"candidate_{idx}"] = "Syntax error or failed provided examples."

        if not surviving:
            return DistinguishResponse(
                status="no_valid_candidates",
                domain=req.domain,
                rejected_candidates=rejected,
                summary="No DSL candidates passed validation and the provided examples.",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if len(surviving) == 1:
            return DistinguishResponse(
                status="agreed",
                domain=req.domain,
                surviving_indices=[surviving[0][0]],
                rejected_candidates=rejected,
                distinguishes_count=1,
                summary=f"Only candidate_{surviving[0][0]} satisfied the provided examples.",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        hyps = [p for _, p in surviving]
        indices = [i for i, _ in surviving]
        beliefs = [1.0 / len(hyps)] * len(hyps)
        existing_keys = {repr(inp) for inp, _ in examples}
        probe_pool = self.smt.generate_candidate_probe_pool(
            hyps, max_pool_size=req.max_probes
        )
        candidate_inputs = [p.value for p in probe_pool if repr(p.value) not in existing_keys]

        scored: List[DistinguishProbeItem] = []
        for x in candidate_inputs:
            ig = self.prober.compute_information_gain(hyps, beliefs, x, timeout=0.3)
            if ig > 0.0:
                out_map: Dict[str, Any] = {}
                groups = set()
                for c_idx, prog in zip(indices, hyps):
                    try:
                        val = prog.evaluate(x, timeout=0.3)
                        out_map[f"candidate_{c_idx}"] = val
                        groups.add(repr(val))
                    except (
                        ValueError,
                        TypeError,
                        SyntaxError,
                        RuntimeError,
                        NameError,
                        AttributeError,
                        KeyError,
                        IndexError,
                        ArithmeticError,
                        LookupError,
                    ) as exc:
                        out_map[f"candidate_{c_idx}"] = f"<ERROR:{type(exc).__name__}>"
                        groups.add(f"__ERR_{c_idx}__")
                scored.append(
                    DistinguishProbeItem(
                        probe_input=x,
                        information_gain=round(ig, 6),
                        distinguishes_count=len(groups),
                        candidate_outputs=out_map,
                    )
                )

        scored.sort(key=lambda d: (-d.information_gain, -d.distinguishes_count, len(repr(d.probe_input))))
        elapsed = (time.perf_counter() - t0) * 1000.0
        if not scored:
            return DistinguishResponse(
                status="agreed",
                domain=req.domain,
                surviving_indices=indices,
                rejected_candidates=rejected,
                distinguishes_count=1,
                probes_evaluated=len(candidate_inputs),
                summary=f"All {len(hyps)} DSL candidates agreed on {len(candidate_inputs)} probes.",
                elapsed_ms=elapsed,
            )

        best = scored[0]
        diff_preview = ", ".join(f"{k} -> {v!r}" for k, v in best.candidate_outputs.items())
        return DistinguishResponse(
            status="distinguished",
            domain=req.domain,
            best_probe_input=best.probe_input,
            candidate_outputs=best.candidate_outputs,
            information_gain=best.information_gain,
            distinguishes_count=best.distinguishes_count,
            surviving_indices=indices,
            rejected_candidates=rejected,
            top_probes=scored[:5],
            probes_evaluated=len(candidate_inputs),
            summary=(
                f"Found distinguishing input {best.probe_input!r} "
                f"(IG={best.information_gain:.3f} bits): {diff_preview}."
            ),
            elapsed_ms=elapsed,
        )

    # ------------------------------------------------------------------
    # Tool 3: eve3_synthesize
    # ------------------------------------------------------------------

    def synthesize(self, req: SynthesizeRequest) -> SynthesizeResponse:
        t0 = time.perf_counter()
        if req.domain != "dsl":
            return SynthesizeResponse(
                status="unsupported_domain",
                domain=req.domain,
                summary="Direct synthesis currently runs in 'dsl' domain. For 'python_pure', generate candidates with the host LLM and use eve3_distinguish + eve3_verify.",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        from eve3.search.controller import SearchController

        examples = [(ex.input, ex.output) for ex in req.examples]
        cfg = EveConfig(
            db_path=self.db_path,
            proposer_mode="generic_enumeration",
            use_oe_enumerator=True,
            oe_timeout_seconds=max(0.5, min(req.timeout_seconds, 3.0)),
            max_falsification_rounds=req.max_rounds,
        )
        controller = SearchController(cfg, knowledge_library=self.library)
        candidates = controller.propose_candidates(examples=examples, strategy="hybrid", max_candidates=12)
        elapsed = (time.perf_counter() - t0) * 1000.0

        if not candidates:
            return SynthesizeResponse(
                status="no_candidate_found",
                domain=req.domain,
                summary="No DSL program satisfied the provided examples within budget.",
                elapsed_ms=elapsed,
            )

        # Sort by description length (MDL)
        candidates.sort(key=lambda c: c.description_length)
        cand_codes = [c.code_str for c in candidates]

        if len(candidates) == 1:
            return SynthesizeResponse(
                status="candidate_found",
                domain=req.domain,
                best_program=cand_codes[0],
                surviving_candidates=cand_codes,
                summary=f"Found single consistent DSL program: {cand_codes[0]}",
                elapsed_ms=elapsed,
            )

        # Multiple candidates survive: compute the best distinguishing probe
        dist_resp = self.distinguish(
            DistinguishRequest(
                candidates=cand_codes,
                examples=req.examples,
                domain="dsl",
                timeout_seconds=max(0.5, min(req.timeout_seconds, 2.0)),
            )
        )
        total_elapsed = (time.perf_counter() - t0) * 1000.0
        status = "ambiguous" if dist_resp.status == "distinguished" else "candidate_found"
        return SynthesizeResponse(
            status=status,
            domain=req.domain,
            best_program=cand_codes[0],
            surviving_candidates=cand_codes,
            distinguishing_probe=dist_resp.best_probe_input,
            distinguishing_outputs=dist_resp.candidate_outputs,
            information_gain=dist_resp.information_gain,
            summary=(
                f"Found {len(cand_codes)} consistent DSL programs. Best (MDL): {cand_codes[0]}. "
                + (dist_resp.summary if dist_resp.best_probe_input is not None else "")
            ).strip(),
            elapsed_ms=total_elapsed,
        )

    # ------------------------------------------------------------------
    # Tool 4: eve3_crystallize
    # ------------------------------------------------------------------

    def crystallize(self, req: CrystallizeRequest) -> CrystallizeResponse:
        stored: List[CrystallizedItem] = []

        if req.domain == "python_pure":
            descs = req.descriptions or []
            for idx, code in enumerate(req.programs):
                valid, target_name, err = validate_python_pure_ast(code)
                if not valid:
                    continue
                sig_info = extract_function_signature(code)
                name = target_name or f"py_pattern_{idx}"
                args_str = ", ".join(sig_info.get("args") or [])
                signature = f"({args_str})"
                try:
                    ast_dump = ast.dump(ast.parse(code, mode="exec"), include_attributes=False)
                except SyntaxError:
                    continue
                ast_hash = hashlib.sha256(ast_dump.encode("utf-8")).hexdigest()
                desc = descs[idx] if idx < len(descs) else ""
                self.library.record_python_pattern(
                    name=name,
                    code=code.strip(),
                    ast_hash=ast_hash,
                    signature=signature,
                    task_family=req.task_family,
                    description=desc,
                )
                stored.append(
                    CrystallizedItem(
                        name=name,
                        domain="python_pure",
                        pattern=code.strip(),
                        signature=signature,
                        task_family=req.task_family,
                        benefit_score=1.0,
                    )
                )
            return CrystallizeResponse(
                ok=True,
                domain="python_pure",
                stored_count=len(stored),
                items=stored,
                db_path=str(self.db_path),
                summary=f"Stored {len(stored)} verified Python pattern(s) in {self.db_path}.",
            )

        # DSL domain: record programs and run AST Anti-Unification + CELF
        corpus: List[Dict[str, Any]] = []
        for code in req.programs:
            try:
                prog = CandidateProgram(code, created_by="agent")
                self.library.record_verified_program(prog, task_family=req.task_family)
                corpus.append(
                    {
                        "code": code,
                        "task_family": req.task_family,
                        "reuse_count": 1,
                    }
                )
            except (ValueError, TypeError, SyntaxError, RuntimeError, KeyError, IndexError, AttributeError):
                continue

        # Combine with existing verified programs for cross-task pattern mining
        for row in self.library.get_all_verified_programs():
            if row["code"] not in {c["code"] for c in corpus}:
                corpus.append(
                    {
                        "code": row["code"],
                        "task_family": row["task_family"],
                        "reuse_count": row.get("reuse_count", 0) + 1,
                    }
                )

        candidates = self.compressor.extract_candidate_abstractions(corpus)
        selected = self.compressor.select_optimal_library(candidates, corpus, use_celf=True)
        for ab in selected:
            op_name = ab.name
            self.library.record_crystallized_operator(
                operator_name=op_name,
                body_sexpr=ab.pattern,
                arity=ab.arity,
                benefit_score=float(ab.cost),
                task_diversity=max(1, len({c["task_family"] for c in corpus})),
            )
            stored.append(
                CrystallizedItem(
                    name=op_name,
                    domain="dsl",
                    pattern=ab.pattern,
                    signature=f"arity={ab.arity}",
                    task_family=req.task_family,
                    benefit_score=float(ab.cost),
                )
            )
        return CrystallizeResponse(
            ok=True,
            domain="dsl",
            stored_count=len(stored),
            items=stored,
            db_path=str(self.db_path),
            summary=f"Recorded {len(req.programs)} DSL program(s) and crystallized {len(stored)} abstraction(s).",
        )

    # ------------------------------------------------------------------
    # Tool 5: eve3_recall
    # ------------------------------------------------------------------

    def recall(self, req: RecallRequest) -> RecallResponse:
        tokens = _tokenize_query(req.query)
        results: List[RecalledItem] = []

        def _score_text(haystack: str, reuse_count: int, base: float = 0.0) -> float:
            if not tokens:
                return base + 1.0 + 0.1 * reuse_count
            low = haystack.lower()
            hits = sum(1 for t in tokens if t in low)
            if hits == 0:
                return 0.0
            return base + (hits / len(tokens)) + 0.1 * min(reuse_count, 20)

        if req.domain in ("all", "python_pure"):
            for row in self.library.get_python_patterns():
                hay = f"{row['name']} {row['signature']} {row['task_family']} {row['description']} {row['code']}"
                score = _score_text(hay, int(row.get("reuse_count", 0)))
                if score > 0.0:
                    results.append(
                        RecalledItem(
                            name=row["name"],
                            domain="python_pure",
                            pattern=row["code"],
                            signature=row["signature"],
                            task_family=row["task_family"],
                            description=row.get("description", ""),
                            score=round(score, 4),
                            reuse_count=int(row.get("reuse_count", 0)),
                        )
                    )

        if req.domain in ("all", "dsl"):
            for row in self.library.get_crystallized_operators():
                hay = f"{row['operator_name']} {row['body_sexpr']} arity {row['arity']}"
                base = min(float(row.get("benefit_score", 0.0)) * 0.05, 0.5)
                score = _score_text(hay, int(row.get("task_diversity_score", 1)), base=base)
                if score > 0.0:
                    results.append(
                        RecalledItem(
                            name=row["operator_name"],
                            domain="dsl",
                            pattern=row["body_sexpr"],
                            signature=f"arity={row['arity']}",
                            task_family="dsl",
                            description="Crystallized DSL operator",
                            score=round(score, 4),
                            reuse_count=int(row.get("task_diversity_score", 1)),
                        )
                    )

        results.sort(key=lambda r: (-r.score, -r.reuse_count, r.name))
        top_items = results[: req.top_k]
        return RecallResponse(
            ok=True,
            query=req.query,
            total_found=len(results),
            items=top_items,
            db_path=str(self.db_path),
        )

