"""Team-relative advantages and reward shaping (spec §2, §5.1, §8.4).

    R_g = S_g * (1 - λ_cost * min(1, T_g / B)),   λ_cost default 0.25
    A_g = (R_g - mean_h R_h) / (std_h R_h + 1e-8)   (population std; a group
          whose returns are all equal yields zero advantages but still counts
          toward the collection budget).

E0/E1/E2 broadcast A_g to every valid generated token of the episode; E4 adds
the per-decision graph residual A_graph (§8.4) scaled by λ_graph.
"""

from __future__ import annotations

import math

from marl.rollout.group_collector import population_std
from marl.types import CompleteGroup, DecisionKey, EpisodeRecord, EpisodeStatus


def episode_score_value(episode: EpisodeRecord, score_mode: str = "binary") -> float:
    """S_g: binary success for s³-style scoring, official continuous score for
    benchmarks configured with ``official_reward`` (e.g. WebShop)."""
    if episode.status != EpisodeStatus.COMPLETED or episode.score is None:
        return 0.0
    if score_mode == "official_reward":
        return float(episode.score.official_score)
    return float(episode.score.success)


def shaped_reward(episode: EpisodeRecord, token_cost_coef: float = 0.0,
                  score_mode: str = "binary") -> float:
    """R_g = S_g (1 - λ_cost min(1, T_g/B)) with the team budget B."""
    s = episode_score_value(episode, score_mode)
    if token_cost_coef <= 0.0:
        return s
    budget = episode.spec.budget.team_token_budget
    t = episode.team_generated_tokens
    return s * (1.0 - token_cost_coef * min(1.0, (t / budget if budget else 0.0)))


def team_advantages(rewards: list) -> list:
    """Group-relative advantage with population std and the 1e-8 divisor."""
    n = len(rewards)
    if n == 0:
        return []
    mean = sum(rewards) / n
    std = population_std(rewards)
    return [(r - mean) / (std + 1e-8) for r in rewards]


def group_advantage_map(group: CompleteGroup, token_cost_coef: float = 0.0,
                        score_mode: str = "binary") -> dict:
    """Broadcast A_g to every decision of the episode (E0/E1/E2 semantics)."""
    rewards = [shaped_reward(ep, token_cost_coef, score_mode)
               for ep in group.ordered_episodes]
    advantages = team_advantages(rewards)
    out: dict = {}
    for ep, advantage in zip(group.ordered_episodes, advantages):
        team_id = ep.spec.team_id
        for decision in ep.decisions:
            out[DecisionKey(team_id=team_id,
                            decision_id=decision["decision_id"])] = advantage
    return out


class TeamAdvantageAssigner:
    """CreditAssigner for E0/E1/E2: A_g broadcast to all valid tokens."""

    def __init__(self, token_cost_coef: float = 0.0, score_mode: str = "binary"):
        self.token_cost_coef = token_cost_coef
        self.score_mode = score_mode

    def assign(self, group: CompleteGroup) -> dict:
        return group_advantage_map(group, self.token_cost_coef, self.score_mode)

    def assign_many(self, groups: list) -> dict:
        out: dict = {}
        for group in groups:
            out.update(self.assign(group))
        return out


# ---------------------------------------------------------------------------
# §8.4 graph residual
# ---------------------------------------------------------------------------


def graph_residuals(raw_credit: dict, token_counts: dict) -> dict:
    """Token-weighted centered graph residual with the s_g floor of 0.1.

    ``raw_credit``: DecisionKey -> signed graph credit c_{g,d};
    ``token_counts``: DecisionKey -> trainable token count n_{g,d}.
    Returns DecisionKey -> A_graph (0.0 outside C_g; empty when |C_g| < 2).
    """
    eligible = [k for k in raw_credit if token_counts.get(k, 0) > 0]
    if len(eligible) < 2:
        return {}
    total_tokens = sum(token_counts[k] for k in eligible)
    mu = sum(raw_credit[k] * token_counts[k] for k in eligible) / total_tokens
    max_dev = max(abs(raw_credit[k] - mu) for k in eligible)
    s = max(0.1, max_dev)
    return {k: (raw_credit[k] - mu) / s for k in eligible}


def combine_advantages(team_advantage: float, graph_advantage: float,
                       lambda_graph: float = 0.25) -> float:
    return team_advantage + lambda_graph * graph_advantage
