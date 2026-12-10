"""System 2: CEGIS Loop (Counterexample-Guided Inductive Synthesis).

Iteratively generates hypotheses, selects maximal information gain probes,
and updates Bayesian posterior distributions with explicit verification statuses.
"""

from enum import Enum
import logging
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

from eve3.config import EveConfig
from eve3.discovery.tree import DiscoveryTree
from eve3.dsl.interpreter import DSLParserError, ExecutionTimeoutError
from eve3.models import Diagnostics, active_diagnostics_scope
from eve3.system1_proposer.generator import HypothesisGenerator
from eve3.system1_proposer.sandbox import CandidateProgram
from eve3.system2_falsifier.bayesian_prober import BayesianProber
from eve3.system2_falsifier.smt_distinguisher import SMTDistinguisher

logger = logging.getLogger(__name__)


class VerificationStatus(str, Enum):
    """Rigorous verification status levels for synthesis outcomes."""
    CANDIDATE_FOUND = "candidate_found"                         # Matches visible examples only
    CONSISTENT_WITH_OBSERVATIONS = "consistent_with_observations" # Survived all active probes, but not tested on held-out suite
    HELD_OUT_TESTS_PASSED = "held_out_tests_passed"             # Empirically verified on unseen hidden test suite
    FORMALLY_VERIFIED = "formally_verified"                     # Proved equivalent across domain via SMT solver
    EXHAUSTED_UNVERIFIED = "exhausted_unverified"               # Search stopped without sufficient confidence or remaining ambiguity
    COLLAPSED = "collapsed"                                     # Version space collapsed (no candidate matches observations)


class CEGISResult:
    """Outcome of CEGIS falsification loop with explicit verification guarantees."""

    def __init__(
        self,
        status: VerificationStatus,
        verified_program: Optional[CandidateProgram],
        rounds_executed: int,
        probes_used: List[Tuple[Any, Any]],  # [(probe_x, oracle_y)]
        final_beliefs: List[float],
        surviving_candidates: List[CandidateProgram],
        held_out_accuracy: Optional[float] = None,
        diagnostics: Optional[Diagnostics] = None,
        discovery_tree: Optional[DiscoveryTree] = None,
    ):
        self.status = status
        self.verified_program = verified_program
        self.rounds_executed = rounds_executed
        self.probes_used = probes_used
        self.final_beliefs = final_beliefs
        self.surviving_candidates = surviving_candidates
        self.held_out_accuracy = held_out_accuracy
        self.diagnostics = diagnostics if diagnostics is not None else Diagnostics()
        self.discovery_tree = discovery_tree

    @property
    def converged(self) -> bool:
        """True ONLY if the program passed held-out test suite or formal SMT verification."""
        return self.status in (
            VerificationStatus.HELD_OUT_TESTS_PASSED,
            VerificationStatus.FORMALLY_VERIFIED,
        )

    def __repr__(self) -> str:
        prog_str = self.verified_program.code_str if self.verified_program else "None"
        return f"<CEGISResult: status={self.status.value}, converged={self.converged}, program={prog_str!r}>"


class CEGISLoop:
    """Orchestrates active falsification between System 1 and System 2."""

    def __init__(
        self,
        config: Optional[EveConfig] = None,
        knowledge_library: Optional[Any] = None,
    ):
        from eve3.search.controller import SearchController
        self.config = config or EveConfig()
        self.knowledge_library = knowledge_library
        self.diagnostics = Diagnostics()
        self.search_controller = SearchController(self.config, self.knowledge_library)
        self.prober = BayesianProber(
            cost_penalty_lambda=self.config.probe_cost_penalty_lambda,
            smoothing_epsilon=self.config.laplace_smoothing_epsilon,
            noise_model=self.config.noise_model,
            prior_mode=self.config.prior_mode,
            mdl_prior_decay=self.config.mdl_prior_decay,
        )
        self.distinguisher = SMTDistinguisher()

    @staticmethod
    def _softmax_behavior_probs(scored_items: List[Tuple[str, float]]) -> Dict[str, float]:
        """Compute normalized softmax behavior policy distribution mu(a|s)."""
        if not scored_items:
            return {}
        max_s = max(score for _, score in scored_items)
        exps = [math.exp(max(-50.0, min(50.0, score - max_s))) for _, score in scored_items]
        total = sum(exps)
        if total <= 0.0:
            uniform = 1.0 / len(scored_items)
            return {label: uniform for label, _ in scored_items}
        return {label: e / total for (label, _), e in zip(scored_items, exps)}

    def run_synthesis(
        self,
        initial_examples: List[Tuple[Any, Any]],
        oracle_fn: Callable[[Any], Any],
        held_out_tests: Optional[List[Tuple[Any, Any]]] = None,
        task_family: str = "generic",
        library_primitives: Optional[List[str]] = None,
        search_strategy: str = "hybrid",
    ) -> CEGISResult:
        """Run active falsification loop, build online branching DiscoveryTree, and validate."""
        run_diag = Diagnostics()
        tree = DiscoveryTree(task_id=task_family)

        with active_diagnostics_scope(run_diag):
            current_examples = list(initial_examples)
            probes_used: List[Tuple[Any, Any]] = []

            # 1. Generate initial hypotheses via unified search controller
            hypotheses = self.search_controller.propose_candidates(
                examples=current_examples,
                strategy=search_strategy,
                max_candidates=self.config.max_hypotheses_per_round,
            )

            current_parent_id = tree.add_node(
                action_type="propose",
                payload={
                    "task_family": task_family,
                    "strategy": search_strategy,
                    "num_hypotheses": len(hypotheses),
                    "candidates": [h.code_str for h in hypotheses[:8]],
                },
                parent_id=None,
                cost=1.0,
                outcome="success" if hypotheses else "falsified",
                available_actions=["propose"],
                behavior_probs={"propose": 1.0},
                behavior_prob=1.0,
            )

            if not hypotheses:
                return CEGISResult(
                    status=VerificationStatus.COLLAPSED,
                    verified_program=None,
                    rounds_executed=0,
                    probes_used=[],
                    final_beliefs=[],
                    surviving_candidates=[],
                    diagnostics=run_diag,
                    discovery_tree=tree,
                )

            beliefs = self.prober.initialize_beliefs(hypotheses)
            repropose_count = 0

            for round_idx in range(1, self.config.max_falsification_rounds + 1):
                # Check high-confidence single hypothesis
                if len(hypotheses) == 1 and beliefs[0] > 0.95:
                    return self._finalize_result(
                        candidate=hypotheses[0],
                        rounds=round_idx,
                        probes=probes_used,
                        beliefs=beliefs,
                        survivors=hypotheses,
                        held_out_tests=held_out_tests,
                        task_family=task_family,
                        diagnostics=run_diag,
                        discovery_tree=tree,
                        parent_node_id=current_parent_id,
                    )

                # Generate candidate probes across all hypothesis pairs
                domain_hint = "list" if (current_examples and isinstance(current_examples[0][0], list)) else "int"
                probe_candidates = self.distinguisher.generate_candidate_probe_pool(
                    hypotheses,
                    domain_hint=domain_hint,
                    max_pool_size=self.config.falsification_probe_pool_size,
                )

                # Filter out inputs already evaluated in current_examples
                seen_inputs = {repr(x) for x, _ in current_examples}
                novel_probes = [p.value for p in probe_candidates if repr(p.value) not in seen_inputs]

                if not novel_probes:
                    best_idx = max(range(len(beliefs)), key=lambda i: beliefs[i])
                    return self._finalize_result(
                        candidate=hypotheses[best_idx],
                        rounds=round_idx,
                        probes=probes_used,
                        beliefs=beliefs,
                        survivors=hypotheses,
                        held_out_tests=held_out_tests,
                        task_family=task_family,
                        diagnostics=run_diag,
                        discovery_tree=tree,
                        parent_node_id=current_parent_id,
                    )

                # Select probe based on configured probe_strategy and record behavior distribution
                scored_pool: List[Tuple[str, Any, float]] = []
                if self.config.probe_strategy == "none":
                    best_idx = max(range(len(beliefs)), key=lambda i: beliefs[i])
                    return self._finalize_result(
                        candidate=hypotheses[best_idx],
                        rounds=round_idx,
                        probes=probes_used,
                        beliefs=beliefs,
                        survivors=hypotheses,
                        held_out_tests=held_out_tests,
                        task_family=task_family,
                        diagnostics=run_diag,
                        discovery_tree=tree,
                        parent_node_id=current_parent_id,
                    )
                elif self.config.probe_strategy == "random":
                    import random
                    best_x = random.Random(42 + round_idx).choice(novel_probes)
                    uniform_p = 1.0 / len(novel_probes)
                    behavior_probs = {f"probe:{repr(p)}": uniform_p for p in novel_probes[:8]}
                    scored_pool = [(f"probe:{repr(p)}", p, 0.0) for p in novel_probes[:8]]
                    chosen_score = 0.0
                else:
                    # Default: "bayesian_ig" — score candidate probes for behavior distribution
                    for p in novel_probes[:8]:
                        ig = self.prober.compute_information_gain(hypotheses, beliefs, p)
                        sc = ig - self.prober.cost_penalty_lambda * 1.0
                        scored_pool.append((f"probe:{repr(p)}", p, sc))
                    best_x, chosen_score = self.prober.select_best_probe(hypotheses, beliefs, novel_probes)
                    if best_x is None:
                        best_idx = max(range(len(beliefs)), key=lambda i: beliefs[i])
                        return self._finalize_result(
                            candidate=hypotheses[best_idx],
                            rounds=round_idx,
                            probes=probes_used,
                            beliefs=beliefs,
                            survivors=hypotheses,
                            held_out_tests=held_out_tests,
                            task_family=task_family,
                            diagnostics=run_diag,
                            discovery_tree=tree,
                            parent_node_id=current_parent_id,
                        )
                    chosen_label = f"probe:{repr(best_x)}"
                    if not any(lbl == chosen_label for lbl, _, _ in scored_pool):
                        scored_pool.append((chosen_label, best_x, float(chosen_score)))
                    behavior_probs = self._softmax_behavior_probs(
                        [(lbl, sc) for lbl, _, sc in scored_pool]
                    )

                chosen_label = f"probe:{repr(best_x)}"
                mu_chosen = behavior_probs.get(chosen_label, 1.0 / max(1, len(scored_pool)))

                # Query Oracle (count all invocations, including failed ones)
                self.diagnostics.record_oracle_query()
                try:
                    oracle_y = oracle_fn(best_x)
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
                    ArithmeticError,
                    LookupError,
                ) as exc:
                    self.diagnostics.record_swallowed_error("cegis_loop.oracle_query", exc)
                    logger.warning("Oracle query failed on probe %r: %s", best_x, exc)
                    continue

                current_examples.append((best_x, oracle_y))
                probes_used.append((best_x, oracle_y))

                # Update Bayesian posterior
                beliefs = self.prober.update_beliefs(hypotheses, beliefs, best_x, oracle_y)

                # Prune hypotheses with negligible belief (falsified)
                survivors = []
                survivor_beliefs = []
                falsified_codes: List[str] = []
                for h, b in zip(hypotheses, beliefs):
                    if b > 1e-4 and not getattr(h, "falsified", False):
                        survivors.append(h)
                        survivor_beliefs.append(b)
                    else:
                        falsified_codes.append(h.code_str)

                # Mount chosen probe and alternative candidate branches onto DiscoveryTree
                chosen_probe_node_id = tree.add_node(
                    action_type="probe",
                    payload={
                        "round": round_idx,
                        "probe_input": best_x,
                        "oracle_output": oracle_y,
                        "ig_score": float(chosen_score),
                        "survivors_after": len(survivors),
                        "falsified_count": len(falsified_codes),
                        "task_family": task_family,
                    },
                    parent_id=current_parent_id,
                    cost=1.0,
                    outcome="success" if survivors else "falsified",
                    available_actions=list(behavior_probs.keys()),
                    behavior_probs=behavior_probs,
                    behavior_prob=mu_chosen,
                )

                # Attach unchosen alternative probe candidates as sibling branches
                for alt_label, alt_probe, alt_score in scored_pool:
                    if alt_label == chosen_label:
                        continue
                    tree.add_node(
                        action_type="probe",
                        payload={
                            "round": round_idx,
                            "probe_input": alt_probe,
                            "ig_score": float(alt_score),
                            "task_family": task_family,
                            "chosen": False,
                        },
                        parent_id=current_parent_id,
                        cost=1.0,
                        outcome="unexplored_branch",
                        available_actions=list(behavior_probs.keys()),
                        behavior_probs=behavior_probs,
                        behavior_prob=behavior_probs.get(alt_label, 1.0 / max(1, len(scored_pool))),
                    )

                # Record falsified candidate branch if any were eliminated
                if falsified_codes:
                    tree.add_node(
                        action_type="falsify",
                        payload={
                            "code": falsified_codes[0],
                            "falsified_codes": falsified_codes[:4],
                            "counterexample": (best_x, oracle_y),
                            "task_family": task_family,
                        },
                        parent_id=chosen_probe_node_id,
                        cost=0.5,
                        outcome="falsified",
                        behavior_probs={"falsify": 1.0},
                        behavior_prob=1.0,
                    )

                current_parent_id = chosen_probe_node_id

                if not survivors:
                    repropose_count += 1
                    if repropose_count > self.config.max_repropose_rounds:
                        return CEGISResult(
                            status=VerificationStatus.COLLAPSED,
                            verified_program=None,
                            rounds_executed=round_idx,
                            probes_used=probes_used,
                            final_beliefs=[],
                            surviving_candidates=[],
                            diagnostics=run_diag,
                            discovery_tree=tree,
                        )
                    # Version space collapse: re-generate hypotheses with updated examples
                    hypotheses = self.search_controller.propose_candidates(
                        examples=current_examples,
                        strategy=search_strategy,
                        max_candidates=self.config.max_hypotheses_per_round,
                    )
                    current_parent_id = tree.add_node(
                        action_type="propose",
                        payload={
                            "task_family": task_family,
                            "repropose_round": repropose_count,
                            "num_hypotheses": len(hypotheses),
                        },
                        parent_id=current_parent_id,
                        cost=1.0,
                        outcome="success" if hypotheses else "falsified",
                        behavior_probs={"propose": 1.0},
                        behavior_prob=1.0,
                    )
                    if not hypotheses:
                        return CEGISResult(
                            status=VerificationStatus.COLLAPSED,
                            verified_program=None,
                            rounds_executed=round_idx,
                            probes_used=probes_used,
                            final_beliefs=[],
                            surviving_candidates=[],
                            diagnostics=run_diag,
                            discovery_tree=tree,
                        )
                    beliefs = self.prober.initialize_beliefs(hypotheses)
                else:
                    hypotheses = survivors
                    b_total = sum(survivor_beliefs)
                    beliefs = [b / b_total for b in survivor_beliefs]

            # Max rounds reached
            best_idx = max(range(len(beliefs)), key=lambda i: beliefs[i])
            return self._finalize_result(
                candidate=hypotheses[best_idx],
                rounds=self.config.max_falsification_rounds,
                probes=probes_used,
                beliefs=beliefs,
                survivors=hypotheses,
                held_out_tests=held_out_tests,
                task_family=task_family,
                diagnostics=run_diag,
                discovery_tree=tree,
                parent_node_id=current_parent_id,
            )

    def _finalize_result(
        self,
        candidate: CandidateProgram,
        rounds: int,
        probes: List[Tuple[Any, Any]],
        beliefs: List[float],
        survivors: List[CandidateProgram],
        held_out_tests: Optional[List[Tuple[Any, Any]]],
        task_family: str,
        diagnostics: Optional[Diagnostics] = None,
        discovery_tree: Optional[DiscoveryTree] = None,
        parent_node_id: Optional[str] = None,
    ) -> CEGISResult:
        """Evaluate candidate on held-out tests and assign honest verification status."""
        import time
        from eve3.models import VerificationEvidence

        if held_out_tests:
            passed = 0
            t0 = time.perf_counter()
            for test_x, expected_y in held_out_tests:
                try:
                    if candidate.evaluate(test_x) == expected_y:
                        passed += 1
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
                    ArithmeticError,
                    LookupError,
                ) as exc:
                    self.diagnostics.record_swallowed_error("cegis_loop.held_out_eval", exc)
                    logger.debug("Held-out test evaluation error on %r: %s", test_x, exc)
            runtime_ms = (time.perf_counter() - t0) * 1000.0

            accuracy = passed / len(held_out_tests)
            is_verified = (accuracy >= 1.0)

            evidence = VerificationEvidence(
                method="held_out_test",
                scope="held_out_suite",
                passed=is_verified,
                runtime_ms=runtime_ms,
            )
            candidate.attach_evidence(evidence)

            if discovery_tree is not None:
                discovery_tree.add_node(
                    action_type="verify",
                    payload={
                        "code": candidate.code_str,
                        "task_family": task_family,
                        "held_out_accuracy": accuracy,
                    },
                    parent_id=parent_node_id,
                    cost=0.5,
                    outcome="verified" if is_verified else "falsified",
                    behavior_probs={"verify": 1.0},
                    behavior_prob=1.0,
                )

            if is_verified:
                if self.knowledge_library is not None:
                    self.knowledge_library.record_verified_program(
                        candidate, task_family=task_family
                    )
                return CEGISResult(
                    status=VerificationStatus.HELD_OUT_TESTS_PASSED,
                    verified_program=candidate,
                    rounds_executed=rounds,
                    probes_used=probes,
                    final_beliefs=beliefs,
                    surviving_candidates=survivors,
                    held_out_accuracy=1.0,
                    diagnostics=diagnostics,
                    discovery_tree=discovery_tree,
                )
            else:
                return CEGISResult(
                    status=VerificationStatus.EXHAUSTED_UNVERIFIED,
                    verified_program=None,
                    rounds_executed=rounds,
                    probes_used=probes,
                    final_beliefs=beliefs,
                    surviving_candidates=survivors,
                    held_out_accuracy=accuracy,
                    diagnostics=diagnostics,
                    discovery_tree=discovery_tree,
                )

        # No held-out tests provided
        evidence = VerificationEvidence(
            method="unit_test",
            scope="observed_examples",
            passed=True,
        )
        candidate.attach_evidence(evidence)
        if discovery_tree is not None:
            discovery_tree.add_node(
                action_type="verify",
                payload={
                    "code": candidate.code_str,
                    "task_family": task_family,
                    "held_out_accuracy": None,
                },
                parent_id=parent_node_id,
                cost=0.5,
                outcome="verified",
                behavior_probs={"verify": 1.0},
                behavior_prob=1.0,
            )
        return CEGISResult(
            status=VerificationStatus.CONSISTENT_WITH_OBSERVATIONS,
            verified_program=candidate,
            rounds_executed=rounds,
            probes_used=probes,
            final_beliefs=beliefs,
            surviving_candidates=survivors,
            held_out_accuracy=None,
            diagnostics=diagnostics,
            discovery_tree=discovery_tree,
        )

