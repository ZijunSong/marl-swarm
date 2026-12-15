"""Exact token alignment and loss semantics (spec §5.2).

- scoring row of the k-th generated token = len(x) + k - 1
- per-token weight 1/(|B| x team_valid_tokens); equal team totals
- zero-variance groups keep zero advantage but count in |B|
- ReferenceTrainer world_size scaling; microbatch linearity
- LogprobDoctor interceptions
"""

import math

from marl.training.advantages import (TeamAdvantageAssigner, shaped_reward,
                                      team_advantages)
from marl.training.batch import BatchBuilder
from marl.training.loss import (batch_loss, pg_token_terms, scoring_rows,
                                span_loss_terms)
from marl.training.trainer import DoctorThresholds, LogprobDoctor, ReferenceTrainer
from marl.types import CompleteGroup, DecisionKey, TokenSpan, TrainingBatch

from helpers import make_episode_record, sealed


def _chunk_rows(team_id, decisions_spec):
    """decisions_spec: list of n_tokens per decision. Returns (decisions,
    chunk_manifest, prefixes)."""
    decisions = []
    chunks = []
    prefixes = {}
    for i, n in enumerate(decisions_spec):
        rid = f"{team_id}-r{i}"
        ref = f"sha256:{team_id}-p{i}"
        prefixes[ref] = [1, 2, 3]
        chunks.append({"request_id": rid, "decision_id": f"{team_id}-d{i}",
                       "prefix_token_ids_ref": ref,
                       "sampled_token_ids": [100 + j for j in range(n)],
                       "behavior_logprobs": [-0.5] * n})
        decisions.append({
            "decision_id": f"{team_id}-d{i}", "actor_id": "a1", "role": "general",
            "span_ids": [rid], "kind": "work", "validated_uses": [],
            "applied_event_ids": [], "trainable_token_count": n, "text": "x",
            "actor_slot": 0, "team_id": team_id, "visible_refs": []})
    return decisions, chunks, prefixes


def _group(team_id, tokens=(5, 7), success=True, prefix="g"):
    decisions, chunks, prefixes = _chunk_rows(team_id, list(tokens))
    record = make_episode_record(
        team_id=team_id, decisions=decisions, success=success,
        submission=sealed("final_answer", "[1,2]", team_id))
    record.chunk_manifest = chunks
    record.prefixes = prefixes
    record.team_generated_tokens = sum(tokens)
    return record


def _one_group_team(prefix, tokens=(5, 7), success=True):
    ep = _group(f"{prefix}-t", tokens=tokens, success=success)
    return CompleteGroup(task_id="task", group_id=f"{prefix}-g",
                         policy_version="p0", expected_attempts=1,
                         ordered_episodes=[ep])


def test_scoring_rows_are_len_x_plus_k_minus_one():
    assert scoring_rows(10, 3) == [9, 10, 11]
    assert scoring_rows(1, 1) == [0]
    assert scoring_rows(50, 4) == [49, 50, 51, 52]


def test_equal_team_total_weights_with_abs_b_2():
    g1 = _one_group_team("ga", tokens=(5, 7), success=True)
    g2 = _one_group_team("gb", tokens=(3,), success=False)
    groups = [(g1, None), (g2, None)]
    adv = TeamAdvantageAssigner().assign_many([g1, g2])
    batch = BatchBuilder().from_groups(groups, adv)
    assert batch.group_count == 2
    by_team = {}
    for span in batch.spans:
        by_team.setdefault(span.team_id, 0.0)
        by_team[span.team_id] += len(span.sampled_token_ids) * span.token_weight
    # each team contributes exactly 1/|B| of the loss weight
    assert abs(by_team["ga-t"] - 0.5) < 1e-12
    assert abs(by_team["gb-t"] - 0.5) < 1e-12
    # weights are equal inside a team despite different per-decision sizes
    w = [s.token_weight for s in batch.spans if s.team_id == "ga-t"]
    assert len(set(w)) == 1
    assert abs(w[0] - 1.0 / (2 * 12)) < 1e-15


def test_zero_variance_group_zero_advantage_but_counts_in_abs_b():
    g1 = _one_group_team("gz1", tokens=(4,), success=True)
    g2 = _one_group_team("gz2", tokens=(4,), success=True)   # same reward
    rewards = [shaped_reward(ep) for ep in
               (g1.ordered_episodes[0], g2.ordered_episodes[0])]
    assert rewards[0] == rewards[1]
    adv = team_advantages(rewards)
    assert adv == [0.0, 0.0]            # zero variance -> zero advantage
    batch = BatchBuilder().from_groups([(g1, None), (g2, None)],
                                       TeamAdvantageAssigner().assign_many([g1, g2]))
    assert batch.group_count == 2       # still counts toward |B|
    assert all(span.advantage == 0.0 for span in batch.spans)


def test_span_advantage_combines_team_and_graph_with_lambda():
    g = _one_group_team("ge", tokens=(4,), success=True)
    ep = g.ordered_episodes[0]
    key = DecisionKey(team_id=ep.spec.team_id,
                      decision_id=ep.decisions[0]["decision_id"])
    adv_map = {key: {"team": 0.8, "graph": 2.0}}
    batch = BatchBuilder(lambda_graph=0.25).from_groups([(g, None)], adv_map)
    assert abs(batch.spans[0].advantage - (0.8 + 0.25 * 2.0)) < 1e-12
    batch0 = BatchBuilder(lambda_graph=0.0).from_groups([(g, None)], adv_map)
    assert batch0.spans[0].advantage == 0.8   # lambda=0 reduces to E2 exactly


def test_reference_trainer_world_size_invariance():
    g1 = _one_group_team("gw1", tokens=(4, 6))
    g2 = _one_group_team("gw2", tokens=(5,), success=False)
    groups = [(g1, None), (g2, None)]
    batch = BatchBuilder().from_groups(groups, TeamAdvantageAssigner().assign_many([g1, g2]))
    new_logprobs = {i: [lp - 0.1 for lp in span.behavior_logprobs]
                    for i, span in enumerate(batch.spans)}
    one = ReferenceTrainer(world_size=1).update(batch, new_logprobs)
    four = ReferenceTrainer(world_size=4).update(batch, new_logprobs)
    assert one.loss == four.loss
    direct = batch_loss(batch, new_logprobs, 0.2, "grpo_clip", 0.0)
    assert abs(one.loss - direct["loss"]) < 1e-12


def test_microbatch_loss_linearity():
    g1 = _one_group_team("gl1", tokens=(4, 6))
    g2 = _one_group_team("gl2", tokens=(5,), success=False)
    batch = BatchBuilder().from_groups([(g1, None), (g2, None)],
                                       TeamAdvantageAssigner().assign_many([g1, g2]))
    new_logprobs = {i: [lp + 0.05 for lp in span.behavior_logprobs]
                    for i, span in enumerate(batch.spans)}
    full = batch_loss(batch, new_logprobs)
    pieces = 0.0
    for i, span in enumerate(batch.spans):
        sub = TrainingBatch(spans=[span], group_count=batch.group_count)
        pieces += batch_loss(sub, {0: new_logprobs[i]})["loss"]
    assert abs(full["loss"] - pieces) < 1e-12


def test_pg_token_terms_clip_and_icepop_mask():
    term, clipped, masked = pg_token_terms(1.0, 0.5, 0.2, "grpo_clip")
    assert (term, clipped, masked) == (-0.5, False, False)
    # positive advantage: ratio beyond 1+eps is clipped
    term, clipped, masked = pg_token_terms(2.0, 0.5, 0.2, "grpo_clip")
    assert abs(term - (-0.5 * 1.2)) < 1e-12 and clipped
    # negative advantage: clipping below 1-eps
    term, clipped, masked = pg_token_terms(0.5, -0.5, 0.2, "grpo_clip")
    assert abs(term - (0.5 * 0.8)) < 1e-12 and clipped
    # icepop masks ratios outside [0.2, 5.0]
    term, clipped, masked = pg_token_terms(0.1, 0.5, 0.2, "s3_icepop")
    assert term == 0.0 and masked
    term, clipped, masked = pg_token_terms(3.0, 0.5, 0.2, "s3_icepop")
    assert not masked


def test_span_loss_terms_shape():
    span = TokenSpan(team_id="t", decision_id="d", actor_id="a",
                     prefix_token_ids=[1, 2], sampled_token_ids=[3, 4],
                     behavior_logprobs=[0.0, 0.0], advantage=1.0,
                     token_weight=0.1, policy_version="p")
    terms = span_loss_terms(span, [0.0, 0.0])       # ratios 1 -> loss = -A*W*n
    assert terms["n_tokens"] == 2
    assert abs(terms["loss"] - (-1.0 * 0.1 * 2)) < 1e-12


def test_logprob_doctor_intercepts():
    span = TokenSpan(team_id="t", decision_id="d", actor_id="a",
                     prefix_token_ids=[1], sampled_token_ids=[3, 4],
                     behavior_logprobs=[-0.1, -0.2], advantage=1.0,
                     token_weight=0.1, policy_version="p0")
    good = LogprobDoctor(lambda s: list(s.behavior_logprobs))
    report = good.check_span(span)
    assert report["ok"] and report["max_abs_diff"] == 0.0
    wrong_len = LogprobDoctor(lambda s: [-0.1])
    assert "length_mismatch" in wrong_len.check_span(span)["issues"]
    diverging = LogprobDoctor(lambda s: [-3.0, -3.0])
    assert "logprob_divergence" in diverging.check_span(span)["issues"]
    nonfinite = LogprobDoctor(lambda s: [float("nan"), -0.2])
    assert "non_finite" in nonfinite.check_span(span)["issues"]

    g = _one_group_team("gd", tokens=(2,))
    batch = BatchBuilder().from_groups([(g, None)],
                                       TeamAdvantageAssigner().assign_many([g]))
    for span in batch.spans:
        span.policy_version = "other"
    doctor = LogprobDoctor(lambda s: list(s.behavior_logprobs))
    report = doctor.check_batch(batch, policy_version="p0",
                                template_revision="chatml-strict-v1",
                                expected_template_revision="chatml-strict-v1")
    assert not report["ok"]
    assert any(i.startswith("policy_version_mismatch") for i in report["issues"])
    report = doctor.check_batch(batch, policy_version="other",
                                template_revision="rev-x",
                                expected_template_revision="chatml-strict-v1")
    assert any(i.startswith("template_mismatch") for i in report["issues"])
