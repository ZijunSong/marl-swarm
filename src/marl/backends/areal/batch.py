"""Training-row export and the §5.1 team-equal scaling (plan v2 §4.3, §5).

Row export (``to_areal_group``): one ``arun_episode`` result = one task
group; rows are per generation chunk (span) with the *actual* prefix plus the
model-sampled ids.  Tool observations, notifications, other members' text,
framework-inserted terminators and padding are context only (``loss_mask=0``
and zero advantage).  Spans are never merged by default (§4.3: merging is
allowed only when a longer sequence reproduces every segment's conditional
prefix token-exactly).

Team-equal scaling (``prepare_step_batch``): after the framework collected
the whole-step rollout batch, compute ``M`` (teams incl. zero-token ones),
``T_g``, ``T_all`` and replace ``marl_raw_adv`` with

    Â_{g,t} = T_all / (M · T_g) · A_{g,t},      T_g > 0,

so under AReaL's global ``token_mean`` (denominator = all valid tokens of the
step) every team's loss weight is exactly 1/M.  A team with T_g = 0
contributes zero loss but still counts in M via the group manifest; a step
with T_all = 0 is flagged empty (skip optimizer / scheduler; upstream
version-sync and recovery flow still publishes the same weights).
"""

from __future__ import annotations

import re

from marl.envs.base import InfraError
from marl.training.advantages import combine_advantages
from marl.types import CompleteGroup, DecisionKey, EpisodeStatus

MARL_IDENTITY_KEYS = ("marl_task_slot", "marl_team_slot", "marl_retry_index")
MARL_STRING_KEYS = ("marl_task_id", "marl_team_id", "marl_decision_id",
                    "marl_span_id", "marl_group_id")
ROW_TENSOR_KEYS = ("input_ids", "attention_mask", "loss_mask", "logprobs",
                   "versions", "rewards", "marl_raw_adv",
                   "marl_task_slot", "marl_team_slot", "marl_retry_index",
                   "is_truncated")

_RETRY_RE = re.compile(r"-r(\d+)$")


def retry_index_of(team_id: str) -> int:
    m = _RETRY_RE.search(team_id)
    return int(m.group(1)) if m else 0


# ---------------------------------------------------------------------------
# §4.3 题组清单 (group manifest)
# ---------------------------------------------------------------------------


def group_manifest(group: CompleteGroup, adv_map: dict, task_slot: int,
                   weight_version: int, lambda_graph: float) -> dict:
    """Per-task-group audit manifest: all G team ids, official scores, valid
    token counts, retry indexes and a trace summary.  Zero-token teams are
    listed too (they count in M)."""
    teams = []
    for ep in group.ordered_episodes:
        valid = sum(d["trainable_token_count"] for d in ep.decisions)
        teams.append({
            "team_id": ep.spec.team_id,
            "attempt_index": ep.spec.attempt_index,
            "retry_index": retry_index_of(ep.spec.team_id),
            "status": ep.status.value,
            "error_class": ep.error_class.value,
            "official_score": float(ep.score.official_score) if ep.score else 0.0,
            "valid_token_count": int(valid),
            "n_decisions": len(ep.decisions),
            "budget_used": {k: v for k, v in ep.budget_used.items()},
        })
    return {
        "task_id": group.task_id,
        "group_id": group.group_id,
        "task_slot": task_slot,
        "policy_version": group.policy_version,
        "weight_version": int(weight_version),
        "expected_attempts": group.expected_attempts,
        "n_teams": len(group.ordered_episodes),
        "wasted_attempts": group.wasted_attempts,
        "lambda_graph": float(lambda_graph),
        "teams": teams,
        "total_valid_tokens": sum(t["valid_token_count"] for t in teams),
    }


# ---------------------------------------------------------------------------
# §4.3 row export
# ---------------------------------------------------------------------------


def _rows_for_episode(ep, adv_map, weight_version: int, task_slot: int,
                      lambda_graph: float, group_id: str = "") -> tuple:
    """Rows (lists per row) for one episode plus its manifest team entry."""
    prefixes = ep.prefixes or {}
    chunks = {c.get("request_id"): c for c in ep.chunk_manifest}
    team_id = ep.spec.team_id
    team_slot = ep.spec.attempt_index
    retry_index = retry_index_of(team_id)
    official = float(ep.score.official_score) if ep.score else 0.0

    rows = []
    for decision in ep.decisions:
        key = DecisionKey(team_id=team_id,
                          decision_id=decision["decision_id"])
        entry = adv_map.get(key, 0.0)
        if isinstance(entry, dict):
            advantage = combine_advantages(float(entry.get("team", 0.0)),
                                           float(entry.get("graph", 0.0)),
                                           lambda_graph)
        else:
            advantage = float(entry)
        for request_id in decision["span_ids"]:
            chunk = chunks.get(request_id)
            if chunk is None:
                continue
            prefix_ref = chunk.get("prefix_token_ids_ref", "")
            prefix_ids = prefixes.get(prefix_ref, [])
            sampled = list(chunk.get("sampled_token_ids", []))
            logprobs = list(chunk.get("behavior_logprobs", []))
            if len(sampled) != len(logprobs):
                raise InfraError(
                    f"logprob/token length mismatch in span {request_id}")
            if not prefix_ids:
                raise InfraError(
                    f"missing token-exact prefix for span {request_id} "
                    f"(ref={prefix_ref})")
            seq = list(prefix_ids) + sampled
            n = len(seq)
            loss_mask = [0] * len(prefix_ids) + [1] * len(sampled)
            row_logprobs = [0.0] * len(prefix_ids) + [float(v) for v in logprobs]
            versions = [-1] * len(prefix_ids) + [int(weight_version)] * len(sampled)
            raw_adv = [0.0] * len(prefix_ids) + [advantage] * len(sampled)
            rows.append({
                "input_ids": seq,
                "attention_mask": [1] * n,
                "loss_mask": loss_mask,
                "logprobs": row_logprobs,
                "versions": versions,
                "marl_raw_adv": raw_adv,
                "rewards": official,
                "is_truncated": chunk.get("finish_reason") == "length_cap",
                "marl_task_slot": task_slot,
                "marl_team_slot": team_slot,
                "marl_retry_index": retry_index,
                "marl_task_id": group_task_id_of(ep),
                "marl_team_id": team_id,
                "marl_decision_id": decision["decision_id"],
                "marl_span_id": request_id,
                "marl_group_id": group_id,
            })
    return rows


def group_task_id_of(ep) -> str:
    task = ep.spec.task
    return task.task_id if task is not None else ""


def to_areal_group(group: CompleteGroup, adv_map: dict, task_slot: int = 0,
                   weight_version: int = 0, lambda_graph: float = 0.0,
                   torch=None):
    """Export one complete task group as one AReaL trajectory dict.

    Returns ``(traj_dict, manifest)``.  ``traj_dict`` carries one tensor row
    per generation chunk, right-padded to the group's max width, plus the
    ``rollout_group`` reference (row_counts per team, per-team reward
    references).  ``torch`` may be injected for CPU tests; the real entry
    imports areal-side torch lazily.
    """
    if torch is None:
        import torch as _torch
        torch = _torch

    manifest = group_manifest(group, adv_map, task_slot, weight_version,
                              lambda_graph)
    rows = []
    row_counts = []
    for ep in group.ordered_episodes:
        ep_rows = _rows_for_episode(ep, adv_map, weight_version, task_slot,
                                    lambda_graph, group.group_id)
        if not ep_rows:
            # §5.2: a zero-token team keeps its task position through an
            # explicit all-zero-mask transport row (T_g = 0 → zero loss, but
            # the team still counts in M via the manifest).  AReaL's
            # RolloutGroup also requires row_counts >= 1 per logical row.
            ep_rows = [{
                "input_ids": [0], "attention_mask": [1], "loss_mask": [0],
                "logprobs": [0.0], "versions": [-1], "marl_raw_adv": [0.0],
                "rewards": float(ep.score.official_score) if ep.score else 0.0,
                "is_truncated": False,
                "marl_task_slot": task_slot,
                "marl_team_slot": ep.spec.attempt_index,
                "marl_retry_index": retry_index_of(ep.spec.team_id),
                "marl_task_id": group.task_id,
                "marl_team_id": ep.spec.team_id,
                "marl_decision_id": "",
                "marl_span_id": "",
                "marl_group_id": group.group_id,
            }]
            manifest["zero_token_transport"] = \
                manifest.get("zero_token_transport", 0) + 1
        rows.extend(ep_rows)
        row_counts.append(len(ep_rows))

    width = max(len(r["input_ids"]) for r in rows)
    n_rows = len(rows)

    def _pad(values, pad):
        return list(values) + [pad] * (width - len(values))

    input_ids = torch.tensor([_pad(r["input_ids"], 0) for r in rows],
                             dtype=torch.int32)
    attention_mask = torch.tensor([_pad(r["attention_mask"], 0) for r in rows],
                                  dtype=torch.bool)
    loss_mask = torch.tensor([_pad(r["loss_mask"], 0) for r in rows],
                             dtype=torch.int32)
    logprobs = torch.tensor([_pad(r["logprobs"], 0.0) for r in rows],
                            dtype=torch.float32)
    versions = torch.tensor([_pad(r["versions"], -1) for r in rows],
                            dtype=torch.int32)
    raw_adv = torch.tensor([_pad(r["marl_raw_adv"], 0.0) for r in rows],
                           dtype=torch.float32)
    rewards = torch.tensor([float(r["rewards"]) for r in rows],
                           dtype=torch.float32)
    is_truncated = torch.tensor([bool(r["is_truncated"]) for r in rows],
                                dtype=torch.bool)
    slots = {k: torch.tensor([int(r[k]) for r in rows], dtype=torch.int32)
             for k in MARL_IDENTITY_KEYS}

    traj = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "loss_mask": loss_mask,
        "logprobs": logprobs,
        "versions": versions,
        "rewards": rewards,
        "marl_raw_adv": raw_adv,
        "is_truncated": is_truncated,
        **slots,
        # string identity: one entry per row; flattened by the framework's
        # list concat and dropped by prepare_step_batch before dispatch.
        # marl_group_id MUST ride along: load_step_manifests resolves the
        # step's group manifests by it (r12: omitted here → the preprocessor
        # saw zero manifests and the P×G denominator gate tripped).
        "marl_task_id": [r["marl_task_id"] for r in rows],
        "marl_team_id": [r["marl_team_id"] for r in rows],
        "marl_decision_id": [r["marl_decision_id"] for r in rows],
        "marl_span_id": [r["marl_span_id"] for r in rows],
        "marl_group_id": [r["marl_group_id"] for r in rows],
    }
    traj["rollout_group"] = _make_rollout_group(
        row_counts, [float(t["official_score"]) for t in manifest["teams"]])
    return traj, manifest


def _make_rollout_group(row_counts: list, team_rewards: list):
    """AReaL ``RolloutGroup`` when available; duck-typed otherwise."""
    try:
        from areal.utils.data import RolloutGroup
        return RolloutGroup(row_counts=tuple(row_counts),
                            rewards=tuple(team_rewards))
    except Exception:
        from types import SimpleNamespace
        return SimpleNamespace(row_counts=tuple(row_counts),
                               rewards=tuple(team_rewards))


# ---------------------------------------------------------------------------
# §5.1 team-equal scaling over the whole step batch
# ---------------------------------------------------------------------------


def team_token_counts(rollout_batch: list) -> dict:
    """(task_slot, team_slot) -> T_g summed from the actual loss masks."""
    counts: dict = {}
    for traj in rollout_batch:
        loss_mask = traj["loss_mask"]
        for key in ("marl_team_slot", "marl_task_slot"):
            if key not in traj:
                raise InfraError(
                    f"rollout batch is missing identity key {key}; the "
                    f"workflow export contract is broken")
        team_slots = traj["marl_team_slot"].tolist()
        task_slots = traj["marl_task_slot"].tolist()
        sums = traj["loss_mask"].sum(dim=-1).tolist()
        for ts, tk, s in zip(task_slots, team_slots, sums):
            k = (int(ts), int(tk))
            counts[k] = counts.get(k, 0) + int(s)
    return counts


def prepare_step_batch(rollout_batch: list, manifests: list,
                       expected_teams: int | None = None):
    """§5.2 check 2 — whole-step preprocessing before actor advantage
    computation.

    - verifies the P×G denominator against the step manifests
    - computes M / T_g / T_all (manifest counts zero-token teams; masks count
      real trainable tokens)
    - replaces ``marl_raw_adv`` with scaled ``marl_scaled_adv``
    - drops string identity fields before dispatch (§4.3)

    Returns ``(stats, is_empty)``; ``is_empty`` means T_all == 0 → the caller
    skips the optimizer step and LR scheduler (the task schedule is still
    accounted; the same weights are re-published by the normal flow).
    """
    if not rollout_batch:
        return {"M": 0, "T_all": 0, "reason": "no_rollout_batch"}, True

    manifest_teams = 0
    manifest_tokens = 0
    for m in manifests:
        manifest_teams += int(m["n_teams"])
        manifest_tokens += int(m["total_valid_tokens"])

    row_teams = sum(len(getattr(t.get("rollout_group"), "row_counts", ()))
                    for t in rollout_batch)
    if expected_teams is not None and manifest_teams != expected_teams:
        raise InfraError(
            f"step manifests count {manifest_teams} teams, expected "
            f"{expected_teams} (P×G denominator broken)")
    if row_teams != manifest_teams:
        raise InfraError(
            f"rollout batch carries {row_teams} team rows but manifests "
            f"count {manifest_teams} — zero-token teams must keep their "
            f"manifest entry or an all-zero transport row")

    counts = team_token_counts(rollout_batch)
    t_all = sum(counts.values())
    m = manifest_teams
    # masks must agree with the manifests' token accounting
    if t_all != manifest_tokens:
        raise InfraError(
            f"trainable token mismatch: masks count {t_all}, manifests "
            f"count {manifest_tokens}")

    stats = {
        "M": m,
        "n_task_groups": len(rollout_batch),
        "T_all": t_all,
        "team_token_counts": {f"{ts}:{tk}": v
                              for (ts, tk), v in sorted(counts.items())},
        "n_zero_token_teams": sum(1 for v in counts.values() if v == 0),
    }
    if t_all == 0:
        # keep the batch self-consistent for downstream code: the advantage
        # hook reads marl_scaled_adv unconditionally, so provide it (zeros —
        # every trainable position is masked out anyway) before flagging the
        # empty step; the caller skips ppo_update / LR scheduler
        for traj in rollout_batch:
            traj["marl_scaled_adv"] = traj["marl_raw_adv"].clone().zero_()
            for key in MARL_STRING_KEYS:
                traj.pop(key, None)
            traj.pop("rollout_group", None)
        stats["reason"] = "empty_batch_all_zero_masks"
        return stats, True

    # one released weight version per collection batch (§5.3): the sampled
    # positions of every row must carry the same version
    step_versions = set()
    for traj in rollout_batch:
        versions = traj["versions"][traj["loss_mask"].bool()]
        if versions.numel():
            step_versions.update(int(v) for v in versions.unique().tolist())
    if len(step_versions) > 1:
        raise InfraError(
            f"mixed weight versions inside one update batch: {sorted(step_versions)}")

    for traj in rollout_batch:
        raw = traj["marl_raw_adv"].float()
        team_slots = traj["marl_team_slot"].tolist()
        task_slots = traj["marl_task_slot"].tolist()
        scaled = raw.clone()
        for r, (ts, tk) in enumerate(zip(task_slots, team_slots)):
            t_g = counts.get((int(ts), int(tk)), 0)
            if t_g > 0:
                scaled[r] = raw[r] * (t_all / (m * t_g))
            # T_g == 0: raw is already all-zero on that row
        traj["marl_scaled_adv"] = scaled
        # §4.3: string identity fields are journaled and verified above, then
        # removed before the batch reaches the actor
        for key in MARL_STRING_KEYS:
            traj.pop(key, None)
        traj.pop("rollout_group", None)
    return stats, False
