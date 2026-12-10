"""Comprehensive verification tests for EVE-3 Post-S6 Upgrades (Issues #3-#8)."""

import json
from pathlib import Path
import tempfile
import time
import unittest

from eve3.config import EveConfig
from eve3.discovery.tree import DiscoveryTree, ReplaySimulator
from eve3.dsl.interpreter import SExprParser
from eve3.models import CandidateProgram
from eve3.plasticity import (
    AdapterBank,
    ConsolidationConfig,
    RegressionGate,
    RegressionGateConfig,
    SleepConsolidator,
)
from eve3.search.controller import SearchController
from eve3.system1_proposer.generator import HypothesisGenerator
from eve3.system2_falsifier.cegis_loop import CEGISLoop
from eve3.system2_falsifier.smt_distinguisher import SMTDistinguisher, SMTSupportLevel
from eve3.system3_crystallizer.library import KnowledgeLibrary
from eve3.system3_crystallizer.value_compressor import CandidateAbstraction, ValueCompressor


class TestIssue3SMTMaskedListAndPreClustering(unittest.TestCase):
    """Issue #3: Symbolic masked list support for filter/fold/is_even + O(N^2) pre-clustering."""

    def test_ast_support_matrix_includes_filter_fold_is_even_sum(self):
        dist = SMTDistinguisher()
        for code in (
            "(filter (lambda (a) (is_even a)) x)",
            "(sum (filter (lambda (a) (is_even a)) x))",
            "(fold (lambda (acc a) (+ acc a)) 0 x)",
            "(cons 1 (concat x (reverse x)))",
            "(filter (lambda (a) (is_odd a)) (map (lambda (a) (+ a 1)) x))",
        ):
            level, reason = dist.check_ast_support(SExprParser.parse(code))
            self.assertEqual(
                level,
                SMTSupportLevel.BOUNDED_SUPPORT,
                f"Expected BOUNDED_SUPPORT for {code}, got {level} ({reason})",
            )

    def test_pre_clustering_reduces_pairwise_calls_by_over_70_percent(self):
        # 16 distinct list hypotheses that are distinguishable on default seed probes
        codes = [
            "x",
            "(reverse x)",
            "(tail x)",
            "(map (lambda (a) (+ a 1)) x)",
            "(map (lambda (a) (+ a 2)) x)",
            "(map (lambda (a) (+ a 3)) x)",
            "(map (lambda (a) (- a 1)) x)",
            "(map (lambda (a) (* a 2)) x)",
            "(map (lambda (a) (* a 3)) x)",
            "(map (lambda (a) (neg a)) x)",
            "(filter (lambda (a) (is_even a)) x)",
            "(filter (lambda (a) (is_odd a)) x)",
            "(filter (lambda (a) (gt a 0)) x)",
            "(filter (lambda (a) (gt a 2)) x)",
            "(filter (lambda (a) (lt a 5)) x)",
            "(reverse (tail x))",
        ]
        hyps = [CandidateProgram(c) for c in codes]

        # Count find_distinguishing_input invocations with and without pre-clustering
        dist_no_cluster = SMTDistinguisher()
        calls_no_cluster = 0
        orig_find_nc = dist_no_cluster.find_distinguishing_input

        def tracked_nc(*args, **kwargs):
            nonlocal calls_no_cluster
            calls_no_cluster += 1
            return orig_find_nc(*args, **kwargs)

        dist_no_cluster.find_distinguishing_input = tracked_nc
        dist_no_cluster.generate_candidate_probe_pool(
            hyps, domain_hint="list", max_pool_size=32, enable_pre_clustering=False
        )

        dist_clustered = SMTDistinguisher()
        calls_clustered = 0
        orig_find_c = dist_clustered.find_distinguishing_input

        def tracked_c(*args, **kwargs):
            nonlocal calls_clustered
            calls_clustered += 1
            return orig_find_c(*args, **kwargs)

        dist_clustered.find_distinguishing_input = tracked_c
        probes = dist_clustered.generate_candidate_probe_pool(
            hyps, domain_hint="list", max_pool_size=32, enable_pre_clustering=True
        )

        self.assertGreater(len(probes), 0)
        self.assertGreater(calls_no_cluster, 0)
        reduction = 1.0 - (calls_clustered / calls_no_cluster)
        self.assertGreaterEqual(
            reduction,
            0.70,
            f"Expected >= 70% pairwise call reduction, got {reduction:.1%} ({calls_clustered} vs {calls_no_cluster})",
        )

    def test_z3_filter_and_fold_symbolic_solving_when_z3_available(self):
        dist = SMTDistinguisher()
        if not dist._z3_available:
            self.skipTest("z3-solver not installed in this environment")

        p1 = CandidateProgram("(sum (filter (lambda (a) (is_even a)) x))")
        p2 = CandidateProgram("(sum (filter (lambda (a) (is_odd a)) x))")
        probe = dist.find_distinguishing_input(p1, p2, domain_hint="list")
        self.assertIsNotNone(probe)
        self.assertEqual(probe.source, "smt_symbolic")
        self.assertEqual(dist.diagnostics.z3_fallbacks, 0)
        self.assertNotEqual(p1.evaluate(probe.value), p2.evaluate(probe.value))

        f1 = CandidateProgram("(fold (lambda (acc a) (+ acc a)) 0 x)")
        f2 = CandidateProgram("(fold (lambda (acc a) (+ acc a)) 1 x)")
        probe_f = dist.find_distinguishing_input(f1, f2, domain_hint="list")
        self.assertIsNotNone(probe_f)
        self.assertEqual(probe_f.source, "smt_symbolic")
        self.assertEqual(dist.diagnostics.z3_fallbacks, 0)


class TestIssue4TypeDirectedOEAndDynamicConstPool(unittest.TestCase):
    """Issue #4: Type-directed BottomUpOEEnumerator in SearchController + dynamic OOD const_pool."""

    def test_cold_start_depth_ge_5_composite_task(self):
        # Target: (reverse (tail (map (lambda (a) (inc a)) x))) -> AST depth == 5
        examples = [
            ([1, 2, 3], [4, 3]),
            ([10, 20, 30, 40], [41, 31, 21]),
        ]
        cfg = EveConfig(
            proposer_mode="generic_enumeration",
            use_oe_enumerator=True,
            oe_max_size=8,
            oe_timeout_seconds=3.0,
        )
        ctrl = SearchController(config=cfg, knowledge_library=None)
        cands = ctrl.propose_candidates(examples, strategy="symbolic_only", max_candidates=8)
        self.assertTrue(len(cands) > 0, "Expected SearchController OE to solve depth >= 5 task")
        self.assertTrue(
            any(c.depth >= 5 for c in cands),
            f"Expected at least one depth >= 5 candidate, got depths {[c.depth for c in cands]}",
        )
        # Verify on unseen held-out test
        self.assertTrue(any(c.evaluate([5, 6, 7]) == [8, 7] for c in cands))

    def test_ood_constants_benchmark_100_percent_with_crystallized_macros(self):
        repo_root = Path(__file__).resolve().parents[1]
        ood_path = repo_root / "benchmarks" / "ood_constants.json"
        data = json.loads(ood_path.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmpdir:
            lib = KnowledgeLibrary(Path(tmpdir) / "ood_lib.sqlite")
            lib.record_crystallized_operator("map_add", "(map (lambda (a) (+ a $k)) x)", benefit_score=5.0, arity=2)
            lib.record_crystallized_operator("filter_gt", "(filter (lambda (a) (gt a $k)) x)", benefit_score=5.0, arity=2)
            lib.record_crystallized_operator("map_mul", "(map (lambda (a) (* a $k)) x)", benefit_score=5.0, arity=2)

            cfg = EveConfig(proposer_mode="generic_enumeration", use_oe_enumerator=True)
            ctrl = SearchController(config=cfg, knowledge_library=lib)

            solved = 0
            for task in data["tasks"]:
                vis = [(e["input"], e["output"]) for e in task["visible_examples"]]
                hid = [(e["input"], e["output"]) for e in task["hidden_tests"]]
                cands = ctrl.propose_candidates(vis, strategy="library_only", max_candidates=8)
                self.assertTrue(
                    len(cands) > 0,
                    f"Library macro failed to bind OOD constant for {task['task_name']}",
                )
                if any(all(c.evaluate(x) == y for x, y in hid) for c in cands):
                    solved += 1

        self.assertEqual(solved, len(data["tasks"]), "Expected 100% solve rate on benchmarks/ood_constants.json")


class TestIssue5AntiUnificationAndCELF(unittest.TestCase):
    """Issue #5: AST Anti-Unification multi-slot / higher-order extraction + CELF speedup."""

    def test_multi_slot_constant_anti_unification_no_collision(self):
        vc = ValueCompressor(gamma=0.5)
        programs = [
            {"code": "(map (lambda (a) (+ (* a 2) 1)) x)", "task_family": "affine", "reuse_count": 3},
            {"code": "(map (lambda (a) (+ (* a 3) 5)) x)", "task_family": "affine", "reuse_count": 3},
        ]
        abstractions = vc.extract_candidate_abstractions(programs)
        patterns = [a.pattern for a in abstractions]
        self.assertTrue(
            any("$0" in p and "$1" in p for p in patterns),
            f"Expected >= 2 independent parameter slots ($0, $1), got {patterns}",
        )

        # Verify AST-level multi-slot compression rewriting
        multi_ab = next(a for a in abstractions if "$0" in a.pattern and "$1" in a.pattern and "map" in a.pattern)
        compressed, savings = multi_ab.apply_compression("(map (lambda (a) (+ (* a 7) 9)) x)")
        self.assertIn("7", compressed)
        self.assertIn("9", compressed)
        self.assertGreater(savings, 0)

    def test_higher_order_predicate_slot_extraction(self):
        vc = ValueCompressor(gamma=0.5)
        programs = [
            {"code": "(sum (filter (lambda (a) (is_even a)) x))", "task_family": "comp", "reuse_count": 2},
            {"code": "(sum (filter (lambda (a) (gt a 2)) x))", "task_family": "comp", "reuse_count": 2},
        ]
        abstractions = vc.extract_candidate_abstractions(programs)
        patterns = [a.pattern for a in abstractions]
        self.assertTrue(
            any("(sum (filter (lambda (a) $0) x))" in p or "(sum (filter $0 x))" in p for p in patterns),
            f"Expected higher-order predicate slot abstraction, got {patterns}",
        )

    def test_no_hardcoded_seed_patterns_on_non_recurring_corpus(self):
        vc = ValueCompressor(gamma=1.0)
        programs = [{"code": "(reverse x)", "task_family": "single", "reuse_count": 1}]
        abstractions = vc.extract_candidate_abstractions(programs)
        self.assertEqual(abstractions, [], "Hardcoded seed_patterns must be completely removed")

    def test_celf_matches_exact_greedy_and_is_fast_on_large_corpus(self):
        vc = ValueCompressor(gamma=1.0)
        programs = []
        for i in range(100):
            k = (i % 5) + 1
            if i % 3 == 0:
                code = f"(map (lambda (a) (+ a {k})) x)"
            elif i % 3 == 1:
                code = f"(filter (lambda (a) (gt a {k})) x)"
            else:
                code = f"(reverse (map (lambda (a) (* a {k})) x))"
            programs.append({"code": code, "task_family": f"fam_{i % 3}", "reuse_count": 2})

        candidates = vc.extract_candidate_abstractions(programs)
        self.assertGreater(len(candidates), 0)

        t0 = time.perf_counter()
        sel_celf = vc.select_optimal_library(candidates, programs, use_celf=True)
        t_celf = time.perf_counter() - t0

        t1 = time.perf_counter()
        sel_naive = vc.select_optimal_library(candidates, programs, use_celf=False)
        t_naive = time.perf_counter() - t1

        self.assertEqual([a.pattern for a in sel_celf], [a.pattern for a in sel_naive])
        self.assertLessEqual(t_celf, t_naive + 0.05)


class TestIssue6FewShotAndSandboxRepairLoop(unittest.TestCase):
    """Issue #6: Few-Shot prompt loading + Sandbox-Guided 2-round Repair Loop + closed accounting."""

    def test_build_prompt_loads_non_benchmark_fewshot_examples(self):
        gen = HypothesisGenerator(EveConfig(proposer_mode="llm_only"))
        prompt = gen.build_prompt([([1, 2], [2, 3])])
        self.assertIn("(tail (tail x))", prompt)
        self.assertIn("(cons 0 x)", prompt)
        self.assertIn("Valid DSL identifiers", prompt)

    def test_sandbox_guided_repair_loop_recovers_and_records_closed_accounting(self):
        prompts_seen = []

        def mock_llm(prompt: str, max_cands: int) -> str:
            prompts_seen.append(prompt)
            if len(prompts_seen) == 1:
                # Round 0: 1 syntax error, 1 exec error (NameError), 1 wrong output
                return "\n".join([
                    "(map (+ 1",
                    "(unknown_prim x)",
                    "(reverse x)",
                ])
            # Round 1 (repair): fixes the error and emits the valid solution
            return "(map (lambda (a) (+ a 1)) x)\n"

        cfg = EveConfig(proposer_mode="llm_only", llm_max_repair_rounds=2)
        gen = HypothesisGenerator(config=cfg, llm_backend=mock_llm)
        examples = [([1, 2, 3], [2, 3, 4]), ([0, -1], [1, 0])]

        cands = gen.generate_hypotheses(examples, max_candidates=4)
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0].code_str, "(map (lambda (a) (+ a 1)) x)")
        self.assertEqual(len(prompts_seen), 2)
        self.assertIn("Repair Round 1", prompts_seen[1])

        # Verify closed accounting across initial & repair rounds
        diag = gen.diagnostics
        self.assertEqual(len(diag.llm_round_accounting), 2)
        r0 = diag.llm_round_accounting[0]
        self.assertEqual(r0["syntax_invalid"], 1)
        self.assertEqual(r0["exec_error"], 1)
        self.assertEqual(r0["wrong_output"], 1)
        self.assertEqual(r0["passed"], 0)
        self.assertEqual(r0["total"], 3)

        r1 = diag.llm_round_accounting[1]
        self.assertEqual(r1["passed"], 1)
        self.assertEqual(diag.llm_repair_rounds, 1)


class TestIssue7OnlineDiscoveryTreeAndDoublyRobust(unittest.TestCase):
    """Issue #7: CEGISLoop online DiscoveryTree + real behavior_probs + Doubly Robust estimator."""

    def test_cegis_loop_outputs_branching_discovery_tree_with_behavior_probs(self):
        cfg = EveConfig(proposer_mode="generic_enumeration", max_falsification_rounds=5)
        loop = CEGISLoop(cfg)
        # Ambiguous single example: [1, 2] -> [2, 3] could match multiple candidates initially
        examples = [([1, 2], [2, 3])]
        oracle = lambda x: [a + 1 for a in x]
        held_out = [([0, -1, 5], [1, 0, 6]), ([], [])]

        res = loop.run_synthesis(
            initial_examples=examples,
            oracle_fn=oracle,
            held_out_tests=held_out,
            task_family="list_mapping",
        )
        self.assertIsNotNone(res.discovery_tree)
        self.assertIsInstance(res.discovery_tree, DiscoveryTree)
        self.assertGreaterEqual(len(res.discovery_tree.nodes), 2)

        # Verify every decision transition records behavior_probs
        for trans in res.discovery_tree.transitions:
            self.assertIsNotNone(trans.behavior_prob)
            if trans.behavior_probs:
                self.assertAlmostEqual(sum(trans.behavior_probs.values()), 1.0, places=5)

    def test_doubly_robust_reduces_variance_by_at_least_50_percent_vs_is(self):
        # Construct 12 multi-step branching discovery trees with skewed behavior probabilities
        trees = []
        for idx in range(12):
            t = DiscoveryTree(task_id=f"task_{idx}")
            root = t.add_node("propose", {}, cost=1.0, outcome="success", behavior_prob=1.0)
            mu_a = 0.15 + 0.05 * (idx % 6)  # Varying behavior policy probability
            mu_b = 1.0 - mu_a
            n1 = t.add_node(
                "probe",
                {"step": 1},
                parent_id=root,
                cost=1.0 + (idx % 3) * 0.5,
                outcome="success",
                behavior_probs={"probe": mu_a, "alt": mu_b},
                behavior_prob=mu_a,
            )
            t.add_node(
                "probe",
                {"step": 1, "alt": True},
                parent_id=root,
                cost=4.0,
                outcome="unexplored_branch",
                behavior_probs={"probe": mu_a, "alt": mu_b},
                behavior_prob=mu_b,
            )
            mu_v = 0.25 + 0.1 * (idx % 4)
            t.add_node(
                "verify",
                {"code": "(reverse x)"},
                parent_id=n1,
                cost=0.5,
                outcome="verified",
                behavior_probs={"verify": mu_v, "falsify": 1.0 - mu_v},
                behavior_prob=mu_v,
            )
            t.add_node(
                "falsify",
                {"code": "x"},
                parent_id=n1,
                cost=2.0,
                outcome="falsified",
                behavior_probs={"verify": mu_v, "falsify": 1.0 - mu_v},
                behavior_prob=1.0 - mu_v,
            )
            trees.append(t)

        priority_fn = lambda n: 3.0 if n.action_type == "verify" else (2.0 if n.outcome != "unexplored_branch" else 0.1)

        is_stats = ReplaySimulator.evaluate_batch_trees(trees, priority_fn, estimator="is")
        snis_stats = ReplaySimulator.evaluate_batch_trees(trees, priority_fn, estimator="snis")
        dr_stats = ReplaySimulator.evaluate_batch_trees(trees, priority_fn, estimator="doubly_robust")

        self.assertGreater(is_stats["variance"], 0.0)
        self.assertLessEqual(
            dr_stats["variance"],
            is_stats["variance"] * 0.5,
            f"Expected DR variance <= 50% of IS variance (DR={dr_stats['variance']:.4f}, IS={is_stats['variance']:.4f})",
        )
        self.assertLessEqual(snis_stats["variance"], is_stats["variance"])


class TestIssue8WakeSleepLoRADistillation(unittest.TestCase):
    """Issue #8: Dreaming fantasy programs + JSONL corpus + MLX LoRA distillation + RegressionGate."""

    def test_wake_sleep_distillation_commits_adapter_and_loads_into_generator(self):
        bank = AdapterBank(":memory:")
        gate = RegressionGate(RegressionGateConfig(max_family_regression_pct=2.0))
        consolidator = SleepConsolidator(
            adapter_bank=bank,
            regression_gate=gate,
            config=ConsolidationConfig(num_fantasy_programs=8),
        )

        # Build a verified Wake DiscoveryTree
        wake_tree = DiscoveryTree(task_id="list_comp_1")
        r = wake_tree.add_node("propose", {}, cost=1.0, outcome="success")
        wake_tree.add_node(
            "verify",
            {"code": "(sum (filter (lambda (a) (is_even a)) x))", "task_family": "list_composition"},
            parent_id=r,
            cost=0.5,
            outcome="verified",
        )

        # Mock LoRA trainer writing a real safetensors placeholder file
        def mock_lora_trainer(data_dir: Path, adapter_dir: Path, cfg: ConsolidationConfig) -> bool:
            self.assertTrue((data_dir / "train.jsonl").is_file())
            self.assertTrue((data_dir / "valid.jsonl").is_file())
            (adapter_dir / "adapters.safetensors").write_bytes(b"mock_lora_weights")
            return True

        gen = HypothesisGenerator(EveConfig(proposer_mode="llm_only"))

        with tempfile.TemporaryDirectory() as tmpdir:
            res = consolidator.run_wake_sleep_distillation(
                target_family="list_composition",
                trees=[wake_tree],
                crystallized_operators=[
                    {"operator_name": "map_add", "body_sexpr": "(map (lambda (a) (+ a $k)) x)", "arity": 2}
                ],
                work_dir=Path(tmpdir),
                lora_trainer_fn=mock_lora_trainer,
                eval_fn=lambda _adir: (
                    {"list_composition": 0.98},  # candidate improved over 0.90 (FWT +8%, BWT <= 2%)
                    {"list_composition": 0.90},
                    1.0,
                    0.0,
                ),
                generator=gen,
                num_fantasies=8,
            )

            self.assertTrue(res.success, f"Expected distillation commit to succeed: {res.message}")
            self.assertTrue(res.lora_trained)
            self.assertGreaterEqual(res.fantasy_count, 4)
            self.assertIsNotNone(res.weights_path)
            self.assertEqual(gen.adapter_path, res.weights_path)
            active = bank.get_active_adapter("list_composition")
            self.assertIsNotNone(active)
            self.assertEqual(active.weights_path, res.weights_path)

        bank.close()

    def test_wake_sleep_distillation_blocks_forgetting_adapter(self):
        bank = AdapterBank(":memory:")
        gate = RegressionGate(RegressionGateConfig(max_family_regression_pct=2.0))
        consolidator = SleepConsolidator(adapter_bank=bank, regression_gate=gate)

        wake_tree = DiscoveryTree(task_id="list_comp_2")
        r = wake_tree.add_node("propose", {}, cost=1.0, outcome="success")
        wake_tree.add_node(
            "verify",
            {"code": "(reverse x)", "task_family": "list_structural"},
            parent_id=r,
            cost=0.5,
            outcome="verified",
        )

        gen = HypothesisGenerator(EveConfig(proposer_mode="llm_only"))

        with tempfile.TemporaryDirectory() as tmpdir:
            res = consolidator.run_wake_sleep_distillation(
                target_family="list_structural",
                trees=[wake_tree],
                work_dir=Path(tmpdir),
                lora_trainer_fn=lambda d, a, c: True,
                eval_fn=lambda _adir: (
                    {"list_structural": 0.70},  # 25% drop -> BWT violates 2.0% threshold!
                    {"list_structural": 0.95},
                    1.0,
                    0.0,
                ),
                generator=gen,
                num_fantasies=4,
            )

            self.assertFalse(res.success)
            self.assertIsNone(gen.adapter_path)
            self.assertIsNone(bank.get_active_adapter("list_structural"))

        bank.close()


if __name__ == "__main__":
    unittest.main()
