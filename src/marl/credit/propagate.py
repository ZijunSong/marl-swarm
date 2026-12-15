"""Backward credit propagation and the E4 credit assigner (spec §8.2–8.4).

The ``propagate`` function is the spec's reference implementation, verbatim:
per-consumer effective weights ``p_uv = b_uv / max(1, sum b_u'v)`` (weak edges
stay weak even as the only parent), reverse traversal, gamma=0.8 per reverse
edge, at most 12 hops, trusted decisions retain eta=0.5 of arriving mass,
root decisions retain everything, intermediate nodes and pure-reference
submits forward, and at max hops the deserving share is kept while the rest
stops.

Graph complexity is O(H(|V|+|E|)) on CPU during training preparation.

``GraphCreditAssigner`` is the E4 ``CreditAssigner``: build graph → anchors →
propagate → token-weighted centered residuals (§8.4) → combine with the team
advantage.  Graph-invalid episodes fall back to the team signal; with
``lambda_graph=0`` its output matches E2 exactly on the same trace.
"""

from __future__ import annotations

from collections import defaultdict

from marl.credit.anchors import compute_anchors
from marl.credit.graph import build_episode_graph
from marl.training.advantages import (TeamAdvantageAssigner, graph_residuals)
from marl.types import CompleteGroup, DecisionKey, EpisodeStatus


def propagate(
    topo_nodes,
    incoming,
    seeds,
    decision_by_node,
    gamma=0.8,
    retain=0.5,
    max_hops=12,
):
    mass = {node: [0.0] * (max_hops + 1) for node in topo_nodes}
    raw_credit = defaultdict(float)
    for node, value in seeds:
        mass[node][0] += value

    for node in reversed(topo_nodes):
        parents = incoming.get(node, ())
        denom = max(1.0, sum(strength for _, strength in parents))
        decision = decision_by_node.get(node)
        keep = (retain if parents else 1.0) if decision is not None else 0.0

        for hops, amount in enumerate(mass[node]):
            if amount == 0.0:
                continue
            if decision is not None:
                raw_credit[decision] += keep * amount
            if hops == max_hops:
                continue
            for parent, strength in parents:
                share = gamma * (1.0 - keep) * amount * strength / denom
                mass[parent][hops + 1] += share

    return dict(raw_credit)


class GraphCreditAssigner:
    """E4: team advantage + lambda_graph * collaboration-graph residual."""

    def __init__(self, token_cost_coef: float = 0.0, score_mode: str = "binary",
                 lambda_graph: float = 0.25, gamma: float = 0.8, retain: float = 0.5,
                 max_hops: int = 12):
        self.team_assigner = TeamAdvantageAssigner(token_cost_coef, score_mode)
        self.lambda_graph = lambda_graph
        self.gamma = gamma
        self.retain = retain
        self.max_hops = max_hops
        self.last_reports: list = []

    # ------------------------------------------------------------------
    def assign_episode(self, record: EpisodeRecord, team_advantage: float) -> dict:
        """DecisionKey -> {"team": A_g, "graph": A_graph} for one episode."""
        out: dict = {}
        team_id = record.spec.team_id
        report = {"team_id": team_id, "mode": "team_fallback"}

        graph = build_episode_graph(record)
        report["graph"] = graph.summary()
        if not graph.topo:
            self.last_reports.append(report)
            for dec in record.decisions:
                out[DecisionKey(team_id=team_id,
                                decision_id=dec["decision_id"])] = {
                    "team": team_advantage, "graph": 0.0}
            return out

        anchors = compute_anchors(record, graph, team_advantage)
        seeds = [(a.node_id, a.value) for a in anchors]
        raw = propagate(
            topo_nodes=graph.topo,
            incoming=graph.incoming,
            seeds=seeds,
            decision_by_node=graph.decision_by_node,
            gamma=self.gamma,
            retain=self.retain,
            max_hops=self.max_hops,
        )
        token_counts = {
            DecisionKey(team_id=team_id, decision_id=dec["decision_id"]):
                dec["trainable_token_count"]
            for dec in record.decisions
            if dec["decision_id"] in {d.decision_id for d in
                                      graph.decision_by_node.values()}
        }
        residuals = graph_residuals(raw, token_counts)
        report["mode"] = "graph"
        report["anchors"] = {a.semantic_key or a.kind: a.value for a in anchors}
        report["raw_credit"] = {f"{k.team_id}:{k.decision_id}": v
                                for k, v in raw.items()}
        report["residuals"] = {f"{k.team_id}:{k.decision_id}": v
                               for k, v in residuals.items()}
        report["credit_decisions"] = len(residuals)   # decisions that actually
        # received graph credit (empty when no comparable anchors flowed)
        report["edge_rows"] = [
            {"src": e.src, "dst": e.dst, "strength": e.strength,
             "edge_type": e.edge_type, "evidence": e.evidence,
             "cross_member": e.cross_member}
            for e in graph.edges]
        self.last_reports.append(report)

        for dec in record.decisions:
            key = DecisionKey(team_id=team_id, decision_id=dec["decision_id"])
            residual = residuals.get(key, 0.0)
            out[key] = {"team": team_advantage, "graph": residual}
        return out

    # -- CreditAssigner protocol ------------------------------------------
    def assign(self, group: CompleteGroup) -> dict:
        from marl.training.advantages import shaped_reward, team_advantages
        reward_list = [shaped_reward(ep, self.team_assigner.token_cost_coef,
                                     self.team_assigner.score_mode)
                       for ep in group.ordered_episodes]
        adv_list = team_advantages(reward_list)
        out: dict = {}
        for ep, adv in zip(group.ordered_episodes, adv_list):
            if ep.status != EpisodeStatus.COMPLETED:
                # infra/failed episodes keep the pure team signal
                for dec in ep.decisions:
                    out[DecisionKey(team_id=ep.spec.team_id,
                                    decision_id=dec["decision_id"])] = {
                        "team": adv, "graph": 0.0}
                continue
            out.update(self.assign_episode(ep, adv))
        return out

    def assign_many(self, groups: list) -> dict:
        out: dict = {}
        for group in groups:
            out.update(self.assign(group))
        return out
