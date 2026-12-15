"""Training batch construction with exact token alignment (spec §5.1, §5.2).

- A ``TokenSpan`` is one trainable segment: the exact generation-time prefix
  plus the tokens the model itself sampled in that segment.  Tool results,
  notifications, other members' text, program-inserted markers and padding
  are context only and never enter the loss.
- Prefixes are stored deduplicated by hash ref and reconstructed token-exact
  at batch build time.
- Per-token weight = 1 / (global_team_count * team_valid_tokens), precomputed
  per update; teams with zero valid tokens contribute zero but still count in
  ``group_count`` (|B|).
"""

from __future__ import annotations

from marl.training.advantages import combine_advantages
from marl.types import (CompleteGroup, DecisionKey, GenerationChunk,
                        TrainingBatch, TokenSpan)


def team_valid_tokens(episode) -> int:
    # decisions are serialized DecisionRecord rows (dicts)
    return sum(d["trainable_token_count"] for d in episode.decisions)


class BatchBuilder:
    def __init__(self, lambda_graph: float = 0.25, advantage_mode: str = "team"):
        self.lambda_graph = lambda_graph
        self.advantage_mode = advantage_mode   # team | collaboration_graph

    def from_groups(self, groups: list, advantage_map: dict,
                    lambda_graph: float | None = None) -> TrainingBatch:
        """``advantage_map``: DecisionKey -> team advantage A_g (E0/E1/E2) or a
        ``{"team": A_g, "graph": A_graph}`` mapping produced by E4's assigner.
        ``groups``: list of ``(CompleteGroup, GroupStats)`` tuples."""
        lam = self.lambda_graph if lambda_graph is None else lambda_graph
        spans: list = []
        group_count = len(groups)

        for group, _stats in groups:
            for episode in group.ordered_episodes:
                team_id = episode.spec.team_id
                valid = team_valid_tokens(episode)
                weight = (1.0 / (group_count * valid)) if valid > 0 and group_count else 0.0
                chunks = {c.get("request_id"): c for c in episode.chunk_manifest}
                prefixes = episode.prefixes or {}
                for decision in episode.decisions:
                    key = DecisionKey(team_id=team_id,
                                      decision_id=decision["decision_id"])
                    entry = advantage_map.get(key, 0.0)
                    if isinstance(entry, dict):
                        team_adv = entry.get("team", 0.0)
                        graph_adv = entry.get("graph", 0.0)
                        advantage = combine_advantages(team_adv, graph_adv, lam)
                    else:
                        advantage = float(entry)
                    for request_id in decision["span_ids"]:
                        chunk = chunks.get(request_id)
                        if chunk is None:
                            continue
                        prefix_ref = chunk.get("prefix_token_ids_ref", "")
                        prefix_ids = prefixes.get(prefix_ref, [])
                        if not prefix_ids:
                            # prefix must be reconstructable token-exact
                            raise ValueError(
                                f"missing prefix for span {request_id} "
                                f"(ref={prefix_ref})")
                        if len(chunk.get("sampled_token_ids", [])) != \
                                len(chunk.get("behavior_logprobs", [])):
                            raise ValueError(
                                f"logprob/token length mismatch in {request_id}")
                        spans.append(TokenSpan(
                            team_id=team_id,
                            decision_id=decision["decision_id"],
                            actor_id=decision["actor_id"],
                            prefix_token_ids=list(prefix_ids),
                            sampled_token_ids=list(chunk["sampled_token_ids"]),
                            behavior_logprobs=list(chunk["behavior_logprobs"]),
                            advantage=advantage,
                            token_weight=weight,
                            policy_version=episode.spec.policy_version,
                            prefix_token_ids_ref=prefix_ref,
                        ))
        return TrainingBatch(
            spans=spans,
            group_count=group_count,
            metadata={
                "total_trainable_tokens": sum(len(s.sampled_token_ids) for s in spans),
                "teams_with_zero_tokens": sum(
                    1 for group, _ in groups
                    for ep in group.ordered_episodes
                    if team_valid_tokens(ep) == 0),
            })


def batch_weight_equivalence(batch_a: TrainingBatch, batch_b: TrainingBatch) -> bool:
    """Two batches with the same tokens/advantages but different chunk
    splits are equivalent iff per-token (advantage, weight) agree — used to
    verify single-process vs gradient-accumulation equality (spec §5.2)."""
    def signature(batch):
        return [(s.team_id, s.decision_id, a, w) for s in batch.spans
                for a, w in [(s.advantage, s.token_weight)]]
    return signature(batch_a) == signature(batch_b)
