"""AReaL backend numeric regressions (plan v2 §5.2 / §6).

Everything runs on CPU with plain python lists + torch tensors (injected) —
no areal install, no GPU.  The §6 headline check: the CPU reference path
(token weight 1/(M·T_g), existing repo semantics) and the AReaL path
(team-equal scaled advantages under the global token_mean reduction) produce
the identical loss, exactly, for ratio = 1 and beyond-clip ratios, positive
and negative advantages, including a zero-token team keeping its task
position through an all-zero transport row.
"""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from marl.backends.areal import train as areal_train  # noqa: E402
from marl.backends.areal.advantage import (compute_fields,  # noqa: E402
                                           to_prediction_positions)
from marl.backends.areal.batch import (  # noqa: E402
    prepare_step_batch, retry_index_of, to_areal_group)
from marl.backends.areal.engine import (ArealRolloutEngine,  # noqa: E402
                                        derive_team_base_seed)
from marl.envs.base import InfraError  # noqa: E402
from marl.training.loss import pg_token_terms  # noqa: E402
from marl.types import (BudgetSpec, CompleteGroup, DecisionKey,  # noqa: E402
                        EpisodeRecord, EpisodeStatus, FinishReason,
                        GenerationChunk, GenerationRequest, ScoreResult,
                        TaskSpec, TeamSpec)

WEIGHT_VERSION = 17


# ---------------------------------------------------------------------------
# fixtures: one task group, three teams (long / short / zero-token)
# ---------------------------------------------------------------------------


def make_task(task_id="task0"):
    return TaskSpec(task_id=task_id, domain="webshop", split="train",
                    source_revision="fixture", evaluator_revision="fixture",
                    public_input={"goal": "buy a mug under $15"},
                    private_eval_ref=None, extra={})


def make_episode(team_id, attempt_index, task, spans, official_score):
    """spans: list of dicts with prefix / sampled / logprobs (+finish)."""
    spec = TeamSpec(
        run_id="tests", group_id=f"{task.task_id}-g0", attempt_index=attempt_index,
        team_id=team_id, policy_version=f"areal-weights-{WEIGHT_VERSION}",
        seed=1, actor_specs=[{"actor_slot": 0, "public_name": "a", "role": "general"}],
        budget=BudgetSpec(), task=task)
    chunk_manifest = []
    prefixes = {}
    decisions = []
    for i, s in enumerate(spans):
        ref = f"{team_id}-pref{i}"
        prefixes[ref] = list(s["prefix"])
        rid = f"{team_id}-req{i}"
        chunk_manifest.append({
            "request_id": rid,
            "prefix_token_ids_ref": ref,
            "sampled_token_ids": list(s["sampled"]),
            "behavior_logprobs": [float(v) for v in s["logprobs"]],
            "finish_reason": s.get("finish", "stop"),
        })
        decisions.append({
            "decision_id": f"{team_id}-d{i}",
            "span_ids": [rid],
            "trainable_token_count": len(s["sampled"]),
        })
    return EpisodeRecord(
        spec=spec, event_manifest=[], chunk_manifest=chunk_manifest,
        decisions=decisions, submission=None,
        score=ScoreResult(official_score=official_score, success=official_score > 0,
                          status="scored", grader_version="fixture"),
        budget_used={}, status=EpisodeStatus.COMPLETED, prefixes=prefixes)


def make_group(task):
    """team0: long (8 trainable tokens, two decisions, one span carries a
    tool observation in the next span's prefix); team1: short (3 tokens);
    team2: zero-token (no decisions)."""
    team0 = make_episode(
        "team-a0", 0, task,
        spans=[
            {"prefix": [101, 102, 103], "sampled": [201, 202, 203, 204],
             "logprobs": [-0.1, -0.2, -0.3, -0.4]},
            # second decision: prefix = context + tool observation tokens
            {"prefix": [101, 102, 103, 201, 202, 203, 204, 301, 302],
             "sampled": [205, 206, 207, 208],
             "logprobs": [-0.5, -0.6, -0.7, -0.8]},
        ],
        official_score=1.0)
    team1 = make_episode(
        "team-a1", 1, task,
        spans=[{"prefix": [401, 402], "sampled": [403, 404, 405],
                "logprobs": [-0.9, -1.0, -1.1]}],
        official_score=0.0)
    team2 = make_episode("team-a2-r1", 2, task, spans=[], official_score=0.0)
    return CompleteGroup(task_id=task.task_id, group_id=f"{task.task_id}-g0",
                         policy_version=f"areal-weights-{WEIGHT_VERSION}",
                         expected_attempts=3,
                         ordered_episodes=[team0, team1, team2],
                         wasted_attempts=1)


def adv_map_for(group, values):
    """DecisionKey -> advantage; values = per-team {decision_idx: adv} or plain
    float broadcast."""
    out = {}
    for ep in group.ordered_episodes:
        for i, dec in enumerate(ep.decisions):
            v = values[ep.spec.team_id] if isinstance(values, dict) else values
            out[DecisionKey(team_id=ep.spec.team_id,
                            decision_id=dec["decision_id"])] = float(v)
    return out


def step_batch_from_group(group, adv_map, task_slot=0, lambda_graph=0.0):
    traj, manifest = to_areal_group(group, adv_map, task_slot=task_slot,
                                    weight_version=WEIGHT_VERSION,
                                    lambda_graph=lambda_graph, torch=torch)
    return [traj], [manifest]


# ---------------------------------------------------------------------------
# §4.3 row export
# ---------------------------------------------------------------------------


def test_row_export_positions_masks_and_versions():
    group = make_group(make_task())
    traj, manifest = to_areal_group(group, adv_map_for(group, 1.0),
                                    weight_version=WEIGHT_VERSION, torch=torch)
    rows = len(traj["input_ids"])
    assert rows == 4                                # 2+1 spans + 1 transport row
    assert manifest["n_teams"] == 3                 # incl. the zero-token team
    assert manifest["zero_token_transport"] == 1
    # team0 spans: 2 rows; team1: 1; team2 transport: 1
    assert traj["rollout_group"].row_counts == (2, 1, 1)
    # every sampled position is masked, versions carry the weight version,
    # context positions are -1 / unmasked
    for r in range(rows):
        lm = traj["loss_mask"][r].tolist()
        ver = traj["versions"][r].tolist()
        assert all(v in (0, 1) for v in lm)
        for i, m in enumerate(lm):
            if m == 1:
                assert ver[i] == WEIGHT_VERSION
            else:
                assert ver[i] == -1
    # team0 span2 prefix includes the tool observation tokens (context-only)
    row1_ids = traj["input_ids"][1].tolist()
    row1_mask = traj["loss_mask"][1].tolist()
    assert row1_ids[:9] == [101, 102, 103, 201, 202, 203, 204, 301, 302]
    assert row1_mask[:9] == [0] * 9 and sum(row1_mask) == 4
    # string identity is carried for the manifest audit, then dropped later
    assert "team-a0" in traj["marl_team_id"]
    assert traj["marl_task_id"][0] == "task0"
    # official score rides the rewards field for statistics
    assert traj["rewards"][0] == 1.0 and traj["rewards"][2] == 0.0
    # valid token accounting matches the masks
    assert manifest["total_valid_tokens"] == 8 + 3
    assert manifest["teams"][2]["valid_token_count"] == 0
    assert manifest["teams"][2]["retry_index"] == 1


def test_retry_index_parsing():
    assert retry_index_of("team-a0") == 0
    assert retry_index_of("team-a2-r1") == 1
    assert retry_index_of("team-a2-r12") == 12


# ---------------------------------------------------------------------------
# §5.1 scaling + §6 headline equivalence
# ---------------------------------------------------------------------------


def test_prepare_step_batch_scaling_math():
    group = make_group(make_task())
    adv = adv_map_for(group, 0.0)
    # give team0 +1.5, team1 -0.5 (two distinct decision ids per team0)
    for key in adv:
        adv[key] = 1.5 if key.team_id == "team-a0" else -0.5
    batch, manifests = step_batch_from_group(group, adv)
    stats, is_empty = prepare_step_batch(batch, manifests, expected_teams=3)
    assert not is_empty
    assert stats["M"] == 3 and stats["T_all"] == 11
    assert stats["n_zero_token_teams"] == 1
    traj = batch[0]
    scaled = traj["marl_scaled_adv"]
    raw = traj["marl_raw_adv"]
    task_slots = traj["marl_task_slot"].tolist()
    team_slots = traj["marl_team_slot"].tolist()
    for r, (ts, tk) in enumerate(zip(task_slots, team_slots)):
        t_g = {0: 8, 1: 3, 2: 0}[tk]
        if t_g:
            f = 11.0 / (3 * t_g)
            assert torch.equal(scaled[r], raw[r] * f)
        else:
            assert torch.count_nonzero(scaled[r]) == 0
    # string identity dropped before dispatch
    for key in ("marl_team_id", "marl_task_id", "marl_group_id",
                "marl_decision_id", "marl_span_id"):
        assert key not in traj
    assert "rollout_group" not in traj


def test_reference_and_areal_loss_paths_agree():
    """§6: CPU reference (1/(M·T_g) token weight) ≡ AReaL path (scaled adv
    under global token_mean), exactly, incl. beyond-clip ratios and both
    advantage signs."""
    group = make_group(make_task())
    adv = adv_map_for(group, 0.0)
    signs = {("team-a0", 0): 1.5, ("team-a0", 1): 1.5,
             ("team-a1", 0): -0.5}
    for key in adv:
        adv[key] = signs.get((key.team_id,
                              int(key.decision_id.rsplit("-d", 1)[1])), -0.25)
    batch, manifests = step_batch_from_group(group, adv)
    stats, _ = prepare_step_batch(batch, manifests, expected_teams=3)
    m, t_all = stats["M"], stats["T_all"]

    # behavior "new logprobs": synthesized so ratios hit 1 and beyond-clip
    # values (0.5 and 1.5) with both advantage signs
    ratios_pool = [1.0, 1.5, 0.5, 1.0, 0.75, 1.25, 1.0, 0.9]
    ratio_iter = iter(ratios_pool * 3)
    token_losses = []      # (ratio, raw_adv, t_g) per trainable token

    traj = batch[0]
    raw = traj["marl_raw_adv"].tolist()
    masks = traj["loss_mask"].tolist()
    team_slots = traj["marl_team_slot"].tolist()
    for r in range(len(raw)):
        t_g = {0: 8, 1: 3, 2: 0}[team_slots[r]]
        for pos, msk in enumerate(masks[r]):
            if msk == 1:
                token_losses.append((next(ratio_iter), raw[r][pos], t_g))

    eps = 0.2
    # path A: reference — token weight 1/(M·T_g), unscaled advantage
    loss_ref = 0.0
    for ratio, a, t_g in token_losses:
        term, _, _ = pg_token_terms(ratio, a, eps)
        loss_ref += term / (m * t_g)
    # path B: AReaL — scaled advantage, global token_mean (denominator T_all)
    loss_areal = 0.0
    for ratio, a, t_g in token_losses:
        term, _, _ = pg_token_terms(ratio, a * (t_all / (m * t_g)), eps)
        loss_areal += term / t_all

    assert loss_areal == pytest.approx(loss_ref, abs=1e-9)
    assert loss_ref != 0.0      # the equivalence check is non-vacuous


def test_lambda_graph_zero_makes_e4_equal_e2():
    """λ_graph = 0 → E4's dict-form advantages collapse to the pure-team
    values on the same trace (E2)."""
    group = make_group(make_task())
    team_vals = adv_map_for(group, 0.0)
    for key in team_vals:
        team_vals[key] = 0.75
    e2_batch, e2_manifests = step_batch_from_group(group, team_vals)
    dict_vals = {k: {"team": 0.75, "graph": -2.0} for k in team_vals}
    e4_batch, e4_manifests = step_batch_from_group(group, dict_vals,
                                                   lambda_graph=0.0)
    assert torch.equal(e2_batch[0]["marl_raw_adv"], e4_batch[0]["marl_raw_adv"])
    # and with λ>0 they differ
    e4_batch_25, _ = step_batch_from_group(group, dict_vals, lambda_graph=0.25)
    assert not torch.equal(e2_batch[0]["marl_raw_adv"],
                           e4_batch_25[0]["marl_raw_adv"])


# ---------------------------------------------------------------------------
# §5.2 step-level audit gates
# ---------------------------------------------------------------------------


def test_empty_batch_flagged():
    group = make_group(make_task())
    for ep in group.ordered_episodes:      # every team loses its tokens
        ep.decisions = []
    traj, manifest = to_areal_group(group, {}, weight_version=WEIGHT_VERSION,
                                    torch=torch)
    stats, is_empty = prepare_step_batch([traj], [manifest], expected_teams=3)
    assert is_empty and stats["T_all"] == 0 and stats["M"] == 3
    # no batch at all
    stats0, empty0 = prepare_step_batch([], [], expected_teams=0)
    assert empty0


def test_expected_teams_mismatch_rejected():
    group = make_group(make_task())
    batch, manifests = step_batch_from_group(group, adv_map_for(group, 1.0))
    with pytest.raises(InfraError):
        prepare_step_batch(batch, manifests, expected_teams=12)


def test_group_manifest_resolved_from_traj(tmp_path):
    """r12 wiring: the preprocessor resolves the step's manifests from the
    batch's ``marl_group_id`` rows.  One traj = one group, so a multi-row
    traj repeats the same gid once per row — load_step_manifests must
    de-duplicate it back to one manifest (per-row loading would inflate
    ``manifest_teams`` and trip the P×G denominator gate)."""
    groups_dir = tmp_path / "groups"
    groups_dir.mkdir()
    group = make_group(make_task())
    traj, manifest = to_areal_group(group, adv_map_for(group, 1.0),
                                    task_slot=0,
                                    weight_version=WEIGHT_VERSION, torch=torch)
    gid = group.group_id
    # the export contract: every row carries the group's id
    row_gids = traj["marl_group_id"]
    assert len(row_gids) == len(traj["input_ids"]) and set(row_gids) == {gid}
    with open(groups_dir / f"{gid}.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    loaded = areal_train.load_step_manifests([traj], str(tmp_path))
    assert len(loaded) == 1 and loaded[0]["n_teams"] == manifest["n_teams"]
    # missing journal entry = contract violation, explicit error (checked on
    # a fresh export: prepare_step_batch drops string identity fields in
    # place by design, so a consumed traj no longer carries the gid)
    traj2, _ = to_areal_group(group, adv_map_for(group, 1.0), task_slot=0,
                              weight_version=WEIGHT_VERSION, torch=torch)
    with pytest.raises(RuntimeError):
        areal_train.load_step_manifests([traj2], str(tmp_path / "nowhere"))
    # and the whole-step audit passes on the reloaded manifest (real wiring)
    stats, is_empty = prepare_step_batch([traj], loaded,
                                         expected_teams=manifest["n_teams"])
    assert not is_empty


def test_preprocess_idempotent_on_consumed_batch():
    """r14: with the patch AND the fallback wrapper both active, the same
    batch can reach marl_step_preprocess twice; the first call consumes the
    string identity fields in place, so a re-entrant call must pass through
    untouched (the manifest gate would otherwise trip on zero gids)."""
    group = make_group(make_task())
    traj, manifest = to_areal_group(group, adv_map_for(group, 1.0),
                                    task_slot=0,
                                    weight_version=WEIGHT_VERSION, torch=torch)
    batch = [traj]
    stats, is_empty = prepare_step_batch(batch, [manifest], expected_teams=3)
    assert not is_empty
    # consumed state: strings dropped, scaled adv attached
    assert "marl_group_id" not in traj and "marl_scaled_adv" in traj
    # re-entrant call passes through without touching any journal/config
    assert areal_train.marl_step_preprocess(batch, None, 0) is False


class _FakeRTensor:
    """Duck-typed AReaL RTensor shard reference (r13): the rollout batch
    reaches the controller with tensors wrapped as HTTP shard references;
    only ``to_local`` and ``shard.shard_id`` are part of the contract."""

    def __init__(self, tensor, sid):
        self._tensor = tensor
        self.shard = types.SimpleNamespace(shard_id=sid)

    def to_local(self):
        return self._tensor


def test_preprocess_localizes_rtensor_fields():
    """r13: the preprocessing materializes exactly the RTensor-wrapped
    fields it reads (loss_mask / adv / slots / versions) in place and
    leaves every other field untouched — the rest of the batch keeps the
    official RTensor round-trip and is localized server-side."""
    group = make_group(make_task())
    traj, manifest = to_areal_group(group, adv_map_for(group, 1.0),
                                    task_slot=0,
                                    weight_version=WEIGHT_VERSION, torch=torch)
    wrapped = {}
    for i, key in enumerate(areal_train._MARL_PREPROCESS_KEYS):
        wrapped[key] = traj[key]
        traj[key] = _FakeRTensor(traj[key], f"sid-{i}")
    sids = areal_train._localize_preprocess_fields([traj])
    assert sids == [f"sid-{i}" for i in range(len(wrapped))]
    for key in areal_train._MARL_PREPROCESS_KEYS:
        assert torch.equal(traj[key], wrapped[key])   # materialized back
    # untouched fields keep their non-tensor / original form
    assert traj["rollout_group"].row_counts == (2, 1, 1)
    # release path must be silent when areal is absent (dev CPU env)
    areal_train._release_fetch_buffer(sids)
    # and the localized batch passes the whole-step audit
    stats, is_empty = prepare_step_batch([traj], [manifest],
                                         expected_teams=manifest["n_teams"])
    assert not is_empty


def test_mask_manifest_token_mismatch_rejected():
    group = make_group(make_task())
    batch, manifests = step_batch_from_group(group, adv_map_for(group, 1.0))
    manifests[0]["total_valid_tokens"] += 1       # corrupt the audit trail
    with pytest.raises(InfraError):
        prepare_step_batch(batch, manifests, expected_teams=3)


def test_mixed_weight_version_step_rejected():
    group = make_group(make_task())
    batch, manifests = step_batch_from_group(group, adv_map_for(group, 1.0))
    other, other_manifest = to_areal_group(
        make_group(make_task("task1")), adv_map_for(make_group(make_task("task1")), 1.0),
        task_slot=1, weight_version=WEIGHT_VERSION + 1, torch=torch)
    with pytest.raises(InfraError):
        prepare_step_batch(batch + [other], manifests + [other_manifest],
                           expected_teams=6)


# ---------------------------------------------------------------------------
# §4.1 engine adapter validation
# ---------------------------------------------------------------------------


class FakeArealEngine:
    def __init__(self, tokens, logps, versions, stop="stop", version=17):
        self.tokens = tokens
        self.logps = logps
        self.versions = versions
        self.stop = stop
        self.version = version
        self.last_request = None

    def get_version(self):
        return self.version

    async def agenerate(self, req):
        from types import SimpleNamespace
        self.last_request = req
        return SimpleNamespace(input_tokens=list(req.input_ids),
                               output_tokens=self.tokens,
                               output_logprobs=self.logps,
                               output_versions=self.versions,
                               stop_reason=self.stop)


def make_request(prefix):
    return GenerationRequest(
        request_id="req-0", decision_id="d0", actor_id="a0", actor_slot=0,
        policy_version="areal-weights-17", prompt_token_ids=list(prefix),
        max_new_tokens=8, sampling={"stop_token_ids": []},
        seed=12345, prefix_token_ids_ref="ref", visible_refs=[])


def run_gen(engine_wrapper, req):
    import asyncio
    return asyncio.run(engine_wrapper.generate(req))


def test_engine_adapter_happy_path_and_seed():
    fake = FakeArealEngine([201, 202], [-0.3, -0.4], [17, 17])
    wrapper = ArealRolloutEngine(fake, context_limit=128)
    chunk = run_gen(wrapper, make_request([101, 102]))
    assert chunk.sampled_token_ids == [201, 202]
    assert chunk.behavior_logprobs == [-0.3, -0.4]
    assert chunk.finish_reason == FinishReason.ENGINE_STOP
    assert wrapper.pinned_version == 17
    # per-request seed reaches the gconfig (§4.1)
    assert fake.last_request.gconfig.seed == 12345
    assert fake.last_request.gconfig.temperature == 1.0
    assert fake.last_request.gconfig.top_p == 1.0


def test_engine_adapter_rejects_mixed_versions_and_abort():
    fake = FakeArealEngine([201, 202, 203], [-0.1, -0.2, -0.3], [17, 17, 18])
    with pytest.raises(InfraError):
        run_gen(ArealRolloutEngine(fake), make_request([101]))

    fake2 = FakeArealEngine([201], [-0.1], [17], stop="abort")
    with pytest.raises(InfraError):
        run_gen(ArealRolloutEngine(fake2), make_request([101]))


def test_engine_adapter_prefix_echo_and_length_cap():
    fake = FakeArealEngine([201], [-0.1], [17])
    # engine does not echo the prefix → rejected
    async def bad_echo(req):
        from types import SimpleNamespace
        return SimpleNamespace(input_tokens=[999], output_tokens=[201],
                               output_logprobs=[-0.1], output_versions=[17],
                               stop_reason="stop")
    fake.agenerate = bad_echo
    with pytest.raises(InfraError):
        run_gen(ArealRolloutEngine(fake), make_request([101, 102]))

    fake2 = FakeArealEngine([201], [-0.1], [17], stop="length")
    chunk = run_gen(ArealRolloutEngine(fake2), make_request([101]))
    assert chunk.finish_reason == FinishReason.LENGTH_CAP

    wrapper = ArealRolloutEngine(FakeArealEngine([201], [-0.1], [17]),
                                 context_limit=4)
    with pytest.raises(InfraError):
        run_gen(wrapper, make_request(list(range(10))))


def test_derive_team_base_seed_is_stable_and_separates_updates():
    s0 = derive_team_base_seed(17, 0, 3)
    s1 = derive_team_base_seed(17, 1, 3)
    s2 = derive_team_base_seed(17, 0, 4)
    assert s0 == derive_team_base_seed(17, 0, 3)
    assert s0 != s1 and s0 != s2 and 0 <= s0 < 2**64


# ---------------------------------------------------------------------------
# §5.2 advantage hook (prediction positions)
# ---------------------------------------------------------------------------


def test_prediction_position_shift():
    v = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    assert to_prediction_positions(v).tolist() == [[2.0, 3.0, 4.0, 0.0]]


def test_advantage_hook_fields():
    # one row: prefix [p0,p1] + sampled [s0,s1,s2]; values on token positions
    data = {
        "loss_mask": torch.tensor([[0, 0, 1, 1, 1]], dtype=torch.int32),
        "marl_scaled_adv": torch.tensor([[0.0, 0.0, 1.5, 1.5, 1.5]]),
        "logprobs": torch.tensor([[0.0, 0.0, -0.3, -0.4, -0.5]]),
        "rewards": torch.tensor([1.0]),
    }
    fields = compute_fields(data)
    # prediction positions: rows 0..1 predict sampled tokens s0..s1; row 2
    # has no next token inside the row → masked out
    assert fields["loss_mask"].tolist() == [[0, 1, 1, 1, 0]]
    assert fields["advantages"].tolist() == [[0.0, 1.5, 1.5, 1.5, 0.0]]
    assert torch.allclose(fields["logprobs"],
                          torch.tensor([[0.0, -0.3, -0.4, -0.5, 0.0]]),
                          atol=1e-6)
    assert fields["rewards"].tolist() == [1.0]
    assert torch.equal(fields["total_rewards"],
                       torch.zeros_like(fields["advantages"]))
    assert torch.equal(fields["kl_rewards"], fields["total_rewards"])
    assert torch.equal(fields["extras"]["input_token_loss_mask"],
                       torch.tensor([[0, 0, 1, 1, 1]], dtype=torch.int32))


# ---------------------------------------------------------------------------
# §8 config assembly + frozen settings
# ---------------------------------------------------------------------------


def test_config_build_and_frozen_validation():
    yaml = {"cluster": {"fileroot": "runs"},
            "marl": {"rollout": {"problems_per_update": 2}}}
    cfg = areal_train.build_areal_config(yaml, "e4", 17)
    assert cfg["trial_name"] == "e4-seed17" and cfg["seed"] == 17
    assert areal_train.validate_frozen_settings(cfg) == []

    bad = areal_train.build_areal_config(
        {"actor": {"eps_clip": 0.3, "adv_norm": "group"}}, "e2", 17)
    problems = areal_train.validate_frozen_settings(bad)
    assert any("eps_clip" in p for p in problems)
    assert any("adv_norm" in p for p in problems)


def test_arm_settings_split():
    assert areal_train.experiment_settings("e0")["team_size"] == 1
    assert areal_train.experiment_settings("e0")["communication"] is False
    assert areal_train.experiment_settings("e4")["advantage"] == \
        "collaboration_graph"
    with pytest.raises(ValueError):
        areal_train.experiment_settings("e9")


def test_shipped_configs_validate():
    cfg_dir = Path(__file__).resolve().parents[1] / "configs" / "areal"
    for name, p, g in [("s3_aggregation_2gpu", 1, 2),
                       ("webshop_2gpu_smoke", 1, 2),
                       ("webshop_8gpu_pilot", 4, 4)]:
        y = areal_train.load_config_yaml(str(cfg_dir / f"{name}.yaml"))
        for arm in ("e0", "e1", "e2", "e4"):
            cfg = areal_train.build_areal_config(y, arm, 17)
            assert areal_train.validate_frozen_settings(cfg) == [], (name, arm)
            mcfg = areal_train.resolve_marl_config(y, arm, 17)
            summary = areal_train.marl_runtime_summary(mcfg, arm, 17)
            assert summary["P"] == p and summary["G"] == g, (name, arm)
            assert summary["expected_teams_per_step"] == p * g
            assert summary["team_size"] == (1 if arm == "e0" else 3)
            assert summary["advantage"] == (
                "collaboration_graph" if arm == "e4" else "team")
            assert 0.0 <= summary["lambda_graph"] <= 1.0


def test_schedule_dataset_roundtrip(tmp_path):
    task = make_task()
    from marl.backends.areal.workflow import task_schedule_row
    row = task_schedule_row(task)
    assert row["task_id"] == "task0"
    # the workflow reconstructs an equal TaskSpec from the row
    from marl.backends.areal.workflow import _task_spec_from_row
    rebuilt = _task_spec_from_row(row)
    assert rebuilt.task_id == task.task_id
    assert rebuilt.domain == task.domain
    assert rebuilt.public_input == task.public_input

    ds = areal_train.TaskScheduleDataset([row])
    assert len(ds) == 1
    item = ds[0]
    assert item["marl_task_slot"] == 0 and item["marl_task"]["task_id"] == "task0"


# ---------------------------------------------------------------------------
# Phase 2 staging (doc s3_phase2_webshop_staging_20261214.md): benchmark
# overrides plumbing + official frozen-goals task builder.  The official
# env itself is NOT exercised here (WS-B probe owns the queue-side check);
# these tests pin the wiring and the fail-closed integrity gate.
# ---------------------------------------------------------------------------


def _write_tiny_frozen_assets(tmp_path, n_goals=12):
    """Fabricate a minimal frozen_goals/frozen_manifest pair with the real
    schema (rsi_webshop_frozen_v1/rsi_webshop_goals_v1)."""
    import hashlib
    goals = [{"asin": f"A{i:05d}", "category": "beauty",
              "instruction_text": f"buy item {i} under $30",
              "price_upper": 30.0, "goal_options": [],
              "weight": 1} for i in range(n_goals)]
    goals_doc = {"schema_version": "rsi_webshop_goals_v1",
                 "freeze_seed": 1, "official_shuffle_seed": 233,
                 "goals": goals}
    blob = json.dumps(goals_doc, sort_keys=True).encode()
    sha = hashlib.sha256(blob).hexdigest()
    manifest = {"schema_version": "rsi_webshop_frozen_v1",
                "goals_file": "frozen_goals.json", "goals_sha256": sha,
                "n_goals": n_goals, "freeze_seed": 1}
    (tmp_path / "frozen_goals.json").write_bytes(
        json.dumps(goals_doc, sort_keys=True).encode())
    (tmp_path / "frozen_manifest.json").write_text(json.dumps(manifest))
    return sha


def _webshop_cfg(tmp_path, fixture_mode):
    from marl.config import resolve_config
    return resolve_config(
        benchmark="webshop",
        overrides={"benchmark": {
            "fixture_mode": fixture_mode,
            "assets": {"webshop_root": str(tmp_path)}}})


def test_official_webshop_tasks_split_and_integrity(tmp_path):
    from marl.cli import official_webshop_tasks
    _write_tiny_frozen_assets(tmp_path)
    cfg = _webshop_cfg(tmp_path, fixture_mode=False)
    # benchmark yaml layer default split start is 1500; the tiny asset has
    # 12 goals so the builder must demand a smaller start
    cfg.benchmark.assets["train_split_start"] = 4
    tasks = official_webshop_tasks(cfg, 3)
    assert [t.task_id for t in tasks] == [
        "official-00004-A00004", "official-00005-A00005",
        "official-00006-A00006"]
    assert all(t.extra["official_goal_index"] == 4 + i
               for i, t in enumerate(tasks))
    assert tasks[0].extra["goal"]["instruction"] == "buy item 4 under $30"
    assert tasks[0].evaluator_revision == "webshop_official_reward_v1"
    assert tasks[0].source_revision.startswith("rsi_webshop_frozen_v1@")
    # schedule-roundtrip: the row the dataset consumes carries the goal
    from marl.backends.areal.workflow import task_schedule_row
    row = task_schedule_row(tasks[0])
    assert row["extra"]["goal"]["official_goal_index"] == 4


def test_official_webshop_tasks_integrity_gate(tmp_path):
    from marl.cli import official_webshop_tasks
    sha = _write_tiny_frozen_assets(tmp_path)
    cfg = _webshop_cfg(tmp_path, fixture_mode=False)
    cfg.benchmark.assets["train_split_start"] = 0
    # tamper the manifest sha -> fail-closed, no tasks
    mp = tmp_path / "frozen_manifest.json"
    bad = json.loads(mp.read_text())
    bad["goals_sha256"] = "0" * 64
    mp.write_text(json.dumps(bad))
    with pytest.raises(RuntimeError, match="sha256 drift"):
        official_webshop_tasks(cfg, 2)


def test_official_webshop_tasks_split_exhaustion(tmp_path):
    from marl.cli import official_webshop_tasks
    _write_tiny_frozen_assets(tmp_path, n_goals=6)
    cfg = _webshop_cfg(tmp_path, fixture_mode=False)
    cfg.benchmark.assets["train_split_start"] = 4
    with pytest.raises(RuntimeError, match="exhausted"):
        official_webshop_tasks(cfg, 8)


def test_benchmark_overrides_plumbing(tmp_path):
    # marl.benchmark_overrides flows through resolve_marl_config into the
    # benchmark layer (fixture_mode flip is the Phase 2 staging switch)
    y = {"marl": {"benchmark": "webshop",
                  "benchmark_overrides": {"fixture_mode": False}}}
    cfg = areal_train.resolve_marl_config(y, "e2", 17)
    assert cfg.benchmark.name == "webshop"
    assert cfg.benchmark.fixture_mode is False
    # fixture default stays true without overrides
    cfg2 = areal_train.resolve_config_if_avail = areal_train \
        .resolve_marl_config({"marl": {"benchmark": "webshop"}}, "e2", 17)
    assert cfg2.benchmark.fixture_mode is True


def test_export_task_schedule_uses_official_tasks(tmp_path):
    _write_tiny_frozen_assets(tmp_path, n_goals=16)
    cfg = _webshop_cfg(tmp_path, fixture_mode=False)
    cfg.benchmark.assets["train_split_start"] = 0
    # n = max(8, problems_per_update*2); the tiny asset must cover it
    cfg.rollout.problems_per_update = 2
    out = areal_train.export_task_schedule(cfg, str(tmp_path / "sched" /
                                                    "task_schedule.jsonl"))
    rows = [json.loads(l) for l in open(out) if l.strip()]
    assert len(rows) == 8
    assert all(r["task_id"].startswith("official-") for r in rows)
    # fixture path unchanged: same call with fixture_mode=true stays fixture
    cfg2 = _webshop_cfg(tmp_path, fixture_mode=True)
    out2 = areal_train.export_task_schedule(cfg2, str(tmp_path / "sched2" /
                                                     "task_schedule.jsonl"))
    rows2 = [json.loads(l) for l in open(out2) if l.strip()]
    assert all(r["task_id"].startswith("ws-fixture-") for r in rows2)


def test_build_adapter_official_gate(tmp_path):
    # fixture_mode=false without importable official env must fail loudly,
    # never silently fall back to fixtures (identity separation 军规)
    from marl.cli import build_adapter
    _write_tiny_frozen_assets(tmp_path)
    cfg = _webshop_cfg(tmp_path, fixture_mode=False)
    cfg.benchmark.assets["webshop_root"] = str(tmp_path)
    with pytest.raises(RuntimeError, match="official env unavailable"):
        build_adapter(cfg)
