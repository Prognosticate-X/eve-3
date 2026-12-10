"""Discovery Tree & Replay Simulator.

Implements the Recursive Self-Improvement (RSI) insight from Dream-RSI:
discovery histories as structured trees enabling zero-marginal-cost counterfactual
policy replay with strict causal reachability, recorded behavior policy
probabilities mu(a|s), and IS / SNIS / Doubly Robust (DR) off-policy estimation.
"""

from dataclasses import dataclass, field
import json
import math
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Set

from eve3.discovery.policy import ExplorationPolicy

VALID_OFF_POLICY_ESTIMATORS = ("is", "snis", "doubly_robust")


@dataclass
class ExplorationTransition:
    """Rigorous state transition record tracking decision context, behavior policy probs, and costs."""
    transition_id: str = field(default_factory=lambda: f"trans_{uuid.uuid4().hex[:8]}")
    parent_state_id: Optional[str] = None
    state_id: str = ""
    policy_version: str = "v1.0.0"
    available_actions: List[str] = field(default_factory=list)
    chosen_action: str = ""
    behavior_probs: Dict[str, float] = field(default_factory=dict)
    behavior_prob: Optional[float] = None
    visible_observations: List[str] = field(default_factory=list)
    outcome_ids: List[str] = field(default_factory=list)
    costs: Dict[str, float] = field(default_factory=dict)
    terminal_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "transition_id": self.transition_id,
            "parent_state_id": self.parent_state_id,
            "state_id": self.state_id,
            "policy_version": self.policy_version,
            "available_actions": self.available_actions,
            "chosen_action": self.chosen_action,
            "behavior_probs": dict(self.behavior_probs),
            "behavior_prob": self.behavior_prob,
            "visible_observations": self.visible_observations,
            "outcome_ids": self.outcome_ids,
            "costs": self.costs,
            "terminal_reason": self.terminal_reason,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExplorationTransition":
        return cls(
            transition_id=data.get("transition_id", f"trans_{uuid.uuid4().hex[:8]}"),
            parent_state_id=data.get("parent_state_id"),
            state_id=data.get("state_id", ""),
            policy_version=data.get("policy_version", "v1.0.0"),
            available_actions=list(data.get("available_actions", [])),
            chosen_action=data.get("chosen_action", ""),
            behavior_probs=dict(data.get("behavior_probs", {})),
            behavior_prob=data.get("behavior_prob"),
            visible_observations=list(data.get("visible_observations", [])),
            outcome_ids=list(data.get("outcome_ids", [])),
            costs=dict(data.get("costs", {})),
            terminal_reason=data.get("terminal_reason"),
        )


class DiscoveryNode:
    """A node in the structured exploration search tree."""

    def __init__(
        self,
        node_id: str,
        parent_id: Optional[str],
        action_type: str,  # 'propose', 'probe', 'falsify', 'verify'
        payload: Dict[str, Any],  # code, probe_input, observation, etc.
        cost: float = 1.0,
        outcome: str = "pending",  # 'success', 'falsified', 'verified', 'timeout', 'unexplored_branch'
        behavior_prob: Optional[float] = None,
        behavior_probs: Optional[Dict[str, float]] = None,
    ):
        self.node_id = node_id
        self.parent_id = parent_id
        self.action_type = action_type
        self.payload = payload
        self.cost = cost
        self.outcome = outcome
        self.behavior_prob = behavior_prob
        self.behavior_probs: Dict[str, float] = dict(behavior_probs) if behavior_probs else {}
        self.timestamp = time.time()
        self.children: List[str] = []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "action_type": self.action_type,
            "payload": self.payload,
            "cost": self.cost,
            "outcome": self.outcome,
            "behavior_prob": self.behavior_prob,
            "behavior_probs": dict(self.behavior_probs),
            "timestamp": self.timestamp,
            "children": self.children,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DiscoveryNode":
        node = cls(
            node_id=data["node_id"],
            parent_id=data["parent_id"],
            action_type=data["action_type"],
            payload=data["payload"],
            cost=data.get("cost", 1.0),
            outcome=data.get("outcome", "pending"),
            behavior_prob=data.get("behavior_prob"),
            behavior_probs=data.get("behavior_probs"),
        )
        node.timestamp = data.get("timestamp", time.time())
        node.children = data.get("children", [])
        return node


class DiscoveryTree:
    """Structured tree representing complete exploration and falsification trajectories."""

    def __init__(self, task_id: str):
        self.task_id = task_id
        self.nodes: Dict[str, DiscoveryNode] = {}
        self.transitions: List[ExplorationTransition] = []
        self.root_id: Optional[str] = None

    def add_node(
        self,
        action_type: str,
        payload: Dict[str, Any],
        parent_id: Optional[str] = None,
        cost: float = 1.0,
        outcome: str = "pending",
        available_actions: Optional[List[str]] = None,
        behavior_probs: Optional[Dict[str, float]] = None,
        behavior_prob: Optional[float] = None,
    ) -> str:
        node_id = str(uuid.uuid4())[:8]

        resolved_probs = dict(behavior_probs) if behavior_probs else {}
        resolved_prob = behavior_prob
        if resolved_prob is None and resolved_probs:
            resolved_prob = resolved_probs.get(action_type)
            if resolved_prob is None and len(resolved_probs) == 1:
                resolved_prob = next(iter(resolved_probs.values()))

        node = DiscoveryNode(
            node_id=node_id,
            parent_id=parent_id,
            action_type=action_type,
            payload=payload,
            cost=cost,
            outcome=outcome,
            behavior_prob=resolved_prob,
            behavior_probs=resolved_probs,
        )
        self.nodes[node_id] = node

        if parent_id is None and self.root_id is None:
            self.root_id = node_id
        elif parent_id in self.nodes:
            self.nodes[parent_id].children.append(node_id)

        # Record formal exploration transition with real behavior policy probabilities
        actions_list = list(available_actions) if available_actions else (
            list(resolved_probs.keys()) if resolved_probs else [action_type]
        )
        trans = ExplorationTransition(
            parent_state_id=parent_id,
            state_id=node_id,
            available_actions=actions_list,
            chosen_action=action_type,
            behavior_probs=resolved_probs,
            behavior_prob=resolved_prob,
            costs={"cost": cost},
            terminal_reason="verified" if outcome == "verified" else None,
        )
        self.transitions.append(trans)

        return node_id

    def get_path_from_root(self, target_node_id: str) -> List[str]:
        """Return the directed causal path of node IDs from root to target."""
        path = []
        curr = target_node_id
        while curr is not None and curr in self.nodes:
            path.append(curr)
            curr = self.nodes[curr].parent_id
        return list(reversed(path))

    def total_cost(self) -> float:
        return sum(node.cost for node in self.nodes.values())

    def to_json(self) -> str:
        return json.dumps({
            "task_id": self.task_id,
            "root_id": self.root_id,
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "transitions": [t.to_dict() for t in self.transitions],
        }, indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> "DiscoveryTree":
        data = json.loads(json_str)
        tree = cls(data["task_id"])
        tree.root_id = data.get("root_id")
        for nid, ndata in data.get("nodes", {}).items():
            tree.nodes[nid] = DiscoveryNode.from_dict(ndata)
        for tdata in data.get("transitions", []):
            tree.transitions.append(ExplorationTransition.from_dict(tdata))
        return tree


class ReplaySimulator:
    """Evaluates counterfactual exploration policies using recorded discovery trees.

    Enforces strict causal reachability and supports three off-policy estimators:
    - "is": Standard Importance Sampling
    - "snis": Self-Normalized Importance Sampling
    - "doubly_robust": Doubly Robust (DR) with empirical subtree value baseline V_hat(s)
    """

    def __init__(self, tree: DiscoveryTree):
        self.tree = tree
        self._value_baseline: Dict[str, float] = self._estimate_state_value_baselines()

    def _estimate_state_value_baselines(self) -> Dict[str, float]:
        """Compute empirical cost-to-go baseline V_hat(s) bottom-up over the tree."""
        v_hat: Dict[str, float] = {}
        if not self.tree.nodes:
            return v_hat

        # Memoized recursive expected remaining cost from node s
        visiting: Set[str] = set()

        def _compute_v(nid: str) -> float:
            if nid in v_hat:
                return v_hat[nid]
            if nid in visiting or nid not in self.tree.nodes:
                return 0.0
            visiting.add(nid)
            node = self.tree.nodes[nid]
            is_terminal = (
                node.outcome == "verified"
                or (node.action_type == "verify" and node.outcome != "falsified")
            )
            if is_terminal or not node.children:
                val = float(node.cost)
            else:
                # Behavior-weighted average of child cost-to-go
                child_vals: List[float] = []
                child_weights: List[float] = []
                for cid in node.children:
                    if cid in self.tree.nodes:
                        cnode = self.tree.nodes[cid]
                        child_vals.append(_compute_v(cid))
                        w = cnode.behavior_prob if (cnode.behavior_prob and cnode.behavior_prob > 0.0) else 1.0
                        child_weights.append(w)
                total_w = sum(child_weights)
                if total_w > 0.0:
                    exp_child = sum(v * w for v, w in zip(child_vals, child_weights)) / total_w
                else:
                    exp_child = 0.0
                val = float(node.cost) + exp_child
            visiting.remove(nid)
            v_hat[nid] = val
            return val

        for nid in self.tree.nodes:
            _compute_v(nid)
        return v_hat

    def _resolve_behavior_prob(self, node: DiscoveryNode, frontier_size: int) -> float:
        """Fetch recorded behavior policy probability mu(a|s), falling back to 1/K if absent."""
        if node.behavior_prob is not None and node.behavior_prob > 0.0:
            return min(1.0, max(1e-4, float(node.behavior_prob)))
        if node.behavior_probs:
            p = node.behavior_probs.get(node.action_type)
            if p is not None and p > 0.0:
                return min(1.0, max(1e-4, float(p)))
        return 1.0 / max(1, frontier_size)

    def evaluate_policy(
        self,
        policy: ExplorationPolicy,
        estimator: str = "doubly_robust",
    ) -> Dict[str, Any]:
        """Convenience method to evaluate a versioned ExplorationPolicy."""
        return self.evaluate_policy_sample_efficiency(
            policy_priority_fn=lambda n: policy.score_node(n.action_type, n.cost),
            estimator=estimator,
        )

    def evaluate_policy_sample_efficiency(
        self,
        policy_priority_fn: Callable[[DiscoveryNode], float],
        min_support_coverage: float = 0.5,
        estimator: str = "doubly_robust",
    ) -> Dict[str, Any]:
        """Simulate an alternative exploration policy by rolling out the tree along its causal frontier.

        Supports `estimator` in {"is", "snis", "doubly_robust"} using recorded real behavior
        policy probabilities mu(a|s).
        """
        if estimator not in VALID_OFF_POLICY_ESTIMATORS:
            raise ValueError(
                f"Invalid estimator {estimator!r}; must be one of {VALID_OFF_POLICY_ESTIMATORS}"
            )

        if not self.tree.nodes or self.tree.root_id is None:
            return {
                "found_verified": False,
                "simulated_cost": 0.0,
                "simulated_steps": 0,
                "causal_path_cost": 0.0,
                "tree_total_cost": 0.0,
                "evaluatable": False,
                "status": "empty_tree",
                "support_coverage": 0.0,
                "is_weights": [],
                "effective_sample_size": 0.0,
                "weight_variance": 0.0,
                "estimator": estimator,
                "estimated_cost": 0.0,
                "is_estimate": 0.0,
                "snis_estimate": 0.0,
                "dr_estimate": 0.0,
                "estimator_variance": 0.0,
            }

        # Initialize frontier strictly at the root
        frontier: Set[str] = {self.tree.root_id}
        explored: Set[str] = set()

        simulated_cost = 0.0
        steps = 0
        found_verified = False
        target_node_id: Optional[str] = None
        supported_decisions = 0
        total_decisions = 0

        step_ratios: List[float] = []
        cum_weights: List[float] = []
        step_costs: List[float] = []
        dr_terms: List[float] = []
        is_terms: List[float] = []
        running_w = 1.0

        root_v = self._value_baseline.get(self.tree.root_id, 0.0)

        while frontier:
            # Policy chooses highest priority node among CURRENTLY REACHABLE frontier nodes
            candidates = [self.tree.nodes[nid] for nid in sorted(frontier)]
            scores = [policy_priority_fn(n) for n in candidates]
            best_idx = max(range(len(candidates)), key=lambda i: scores[i])
            best_node = candidates[best_idx]

            # Target policy probability pi(a|s) via softmax over frontier scores
            if len(candidates) > 1:
                max_s = max(scores)
                exps = [math.exp(max(-50.0, min(50.0, s - max_s))) for s in scores]
                sum_exps = sum(exps)
                probs = [e / sum_exps for e in exps]
                pi_chosen = probs[best_idx]
                mu_chosen = self._resolve_behavior_prob(best_node, len(candidates))
                rho_step = pi_chosen / mu_chosen
                supported_decisions += 1
            else:
                mu_chosen = self._resolve_behavior_prob(best_node, 1)
                rho_step = 1.0 / mu_chosen if best_node.behavior_prob is not None else 1.0
                if best_node.outcome in ("verified", "success") or best_node.action_type == "verify":
                    supported_decisions += 1
                elif any(
                    self.tree.nodes[cid].outcome in ("verified", "success")
                    for cid in best_node.children
                    if cid in self.tree.nodes
                ):
                    supported_decisions += 1

            total_decisions += 1
            step_ratios.append(rho_step)
            running_w = running_w * rho_step
            cum_weights.append(running_w)
            step_costs.append(float(best_node.cost))

            # Value baselines for Doubly Robust TD residual:
            # Q_hat(s, a) = V_hat(best_node)
            # V_hat(s_next) = expected child value of best_node (0 if terminal)
            q_hat = self._value_baseline.get(best_node.node_id, float(best_node.cost))
            is_terminal_verified = (
                best_node.outcome == "verified"
                or (best_node.action_type == "verify" and best_node.outcome != "falsified")
                or (best_node.outcome == "success" and best_node.action_type == "verify")
            )
            if is_terminal_verified or not best_node.children:
                v_next = 0.0
            else:
                v_next = max(0.0, q_hat - float(best_node.cost))

            td_residual = float(best_node.cost) + v_next - q_hat
            dr_terms.append(running_w * td_residual)
            is_terms.append(running_w * float(best_node.cost))

            frontier.remove(best_node.node_id)
            explored.add(best_node.node_id)

            simulated_cost += best_node.cost
            steps += 1

            if is_terminal_verified:
                found_verified = True
                target_node_id = best_node.node_id
                break

            # Add newly unlocked child nodes whose parent is now explored
            for child_id in best_node.children:
                if child_id not in explored and child_id in self.tree.nodes:
                    frontier.add(child_id)

        causal_path_cost = 0.0
        if target_node_id:
            path_from_root = self.tree.get_path_from_root(target_node_id)
            causal_path_cost = sum(self.tree.nodes[nid].cost for nid in path_from_root)

        # Off-policy cost estimates
        is_estimate = sum(is_terms)
        sum_cum_w = sum(cum_weights)
        if sum_cum_w > 0.0 and steps > 0:
            snis_estimate = (sum(w * c for w, c in zip(cum_weights, step_costs)) / sum_cum_w) * steps
        else:
            snis_estimate = simulated_cost
        dr_estimate = root_v + sum(dr_terms)

        if estimator == "is":
            estimated_cost = is_estimate
            active_terms = is_terms
        elif estimator == "snis":
            estimated_cost = snis_estimate
            active_terms = [
                (w / sum_cum_w) * steps * c if sum_cum_w > 0.0 else c
                for w, c in zip(cum_weights, step_costs)
            ]
        else:
            estimated_cost = dr_estimate
            active_terms = dr_terms

        if active_terms:
            mean_t = sum(active_terms) / len(active_terms)
            estimator_variance = sum((t - mean_t) ** 2 for t in active_terms) / len(active_terms)
        else:
            estimator_variance = 0.0

        # Check support coverage and evaluatability
        has_verified_in_tree = any(
            n.outcome == "verified" or (n.action_type == "verify" and n.outcome != "falsified")
            for n in self.tree.nodes.values()
        )

        if not found_verified:
            if not has_verified_in_tree:
                evaluatable = False
                status = "out_of_support"
                support_coverage = 0.0 if total_decisions == 0 else (supported_decisions / total_decisions) * 0.4
            else:
                support_coverage = supported_decisions / total_decisions if total_decisions > 0 else 0.0
                if support_coverage < min_support_coverage:
                    evaluatable = False
                    status = "out_of_support"
                else:
                    evaluatable = True
                    status = "unconverged"
        else:
            support_coverage = 1.0 if total_decisions == 0 else supported_decisions / total_decisions
            evaluatable = True
            status = "evaluatable"

        # Effective Sample Size (ESS) and step weight variance
        if step_ratios:
            sum_w = sum(step_ratios)
            sum_w2 = sum(w * w for w in step_ratios)
            ess = (sum_w * sum_w) / sum_w2 if sum_w2 > 0 else 1.0
            mean_w = sum_w / len(step_ratios)
            weight_var = sum((w - mean_w) ** 2 for w in step_ratios) / len(step_ratios)
        else:
            ess = 0.0
            weight_var = 0.0

        return {
            "found_verified": found_verified,
            "simulated_cost": simulated_cost,
            "simulated_steps": steps,
            "causal_path_cost": causal_path_cost,
            "tree_total_cost": self.tree.total_cost(),
            "evaluatable": evaluatable,
            "status": status,
            "support_coverage": support_coverage,
            "is_weights": step_ratios,
            "effective_sample_size": ess,
            "weight_variance": weight_var,
            "estimator": estimator,
            "estimated_cost": estimated_cost,
            "is_estimate": is_estimate,
            "snis_estimate": snis_estimate,
            "dr_estimate": dr_estimate,
            "estimator_variance": estimator_variance,
        }

    @staticmethod
    def evaluate_batch_trees(
        trees: List[DiscoveryTree],
        policy_priority_fn: Callable[[DiscoveryNode], float],
        estimator: str = "doubly_robust",
    ) -> Dict[str, Any]:
        """Evaluate off-policy estimator mean and empirical variance across multiple trees."""
        if estimator not in VALID_OFF_POLICY_ESTIMATORS:
            raise ValueError(
                f"Invalid estimator {estimator!r}; must be one of {VALID_OFF_POLICY_ESTIMATORS}"
            )
        if not trees:
            return {"estimator": estimator, "mean_estimate": 0.0, "variance": 0.0, "estimates": []}

        estimates: List[float] = []
        for tree in trees:
            sim = ReplaySimulator(tree)
            res = sim.evaluate_policy_sample_efficiency(policy_priority_fn, estimator=estimator)
            estimates.append(float(res["estimated_cost"]))

        mean_est = sum(estimates) / len(estimates)
        variance = sum((e - mean_est) ** 2 for e in estimates) / len(estimates)
        return {
            "estimator": estimator,
            "mean_estimate": mean_est,
            "variance": variance,
            "estimates": estimates,
        }
