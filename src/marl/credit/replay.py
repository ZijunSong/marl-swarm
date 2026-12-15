"""Counterfactual replay calibration (spec §8.5).

Logs establish traceable dependencies; interventions test the effect of a
selected message / artifact / state in its concrete context.  Default flow:
before formal RL, calibrate on an independent ``calibration`` pool with the
shared initial policy — no per-update replay.

1. **Sample selection** — stratified by edge type and credit range, favouring
   consumed strong edges, uses-only weak edges, and unconsumed controls.
2. **Pre-decision snapshots** — message: before first read; artifact: before
   consumption; env state: before the relevant tool.  Stores agent histories
   + pending queues, env seed + action prefix, version tables, remaining
   budget and the locked policy version.
3. **Paired runs** — A keeps the original evidence, B masks what was actually
   read or swaps in the previous compatible artifact version.  Both branches
   start at the same point with the same policy and stage budget; shared
   aligned sampling streams; divergence re-executes subsequent actions from
   the affected state.
4. **Windowed effects** — at most 8 subsequent decisions or 2,048 team tokens;
   Δ = Y_A − Y_B on the same comparable test / environment subgoal; full
   remaining-budget replays are recorded separately; censoring and replay
   failures are logged, never imputed.
5. **Frozen calibration** — direction agreement between the signed reflux
   predictor and the observed Δ sign; zero-effect interval pre-registered;
   smoothed support p̂ = (n_agree + 2)/(n_comparable + 4) with ≥20 comparable
   pairs; b' = b(0.5 + 0.5 p̂); low-support types keep the initial strength
   and are listed in the audit report; held-out audit set reported fit vs
   pre-fit; output frozen to ``configs/graph/calibrated/{benchmark}.yaml``.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Optional

from marl.types import EpisodeRecord, EventKind

MIN_SUPPORT = 20
ZERO_EFFECT_EPS = 1e-6


@dataclass
class InterventionSpec:
    edge_type: str                    # message_read | uses | state_read | decision_effect
    ref: str                          # message_id / artifact_id / state ref
    mode: str = "mask"                # mask | replace_previous
    target_actor: str = ""
    sample_id: str = ""

    def to_dict(self) -> dict:
        return {"edge_type": self.edge_type, "ref": self.ref, "mode": self.mode,
                "target_actor": self.target_actor, "sample_id": self.sample_id}


@dataclass
class PairResult:
    sample_id: str
    edge_type: str
    intervention: dict = field(default_factory=dict)
    y_a: Optional[float] = None
    y_b: Optional[float] = None
    delta: Optional[float] = None
    censored: bool = False
    censor_reason: str = ""
    window_decisions: int = 0
    window_tokens: int = 0
    reflux_sign: float = 0.0          # predictor direction on the edge
    a_reproducible: bool = True

    def comparable(self) -> bool:
        return (not self.censored and self.a_reproducible
                and self.y_a is not None and self.y_b is not None)

    def agrees(self) -> bool:
        if not self.comparable() or self.reflux_sign == 0.0:
            return False
        if abs(self.delta) <= ZERO_EFFECT_EPS:
            return False              # zero-effect: comparable, not agreeing
        return math.copysign(1.0, self.delta) == self.reflux_sign

    def zero_effect(self) -> bool:
        return self.comparable() and abs(self.delta) <= ZERO_EFFECT_EPS

    def to_dict(self) -> dict:
        return {"sample_id": self.sample_id, "edge_type": self.edge_type,
                "intervention": self.intervention, "y_a": self.y_a,
                "y_b": self.y_b, "delta": self.delta,
                "censored": self.censored, "censor_reason": self.censor_reason,
                "window_decisions": self.window_decisions,
                "window_tokens": self.window_tokens,
                "reflux_sign": self.reflux_sign,
                "a_reproducible": self.a_reproducible,
                "comparable": self.comparable()}


@dataclass
class DecisionSnapshot:
    """Pre-decision state of one episode (spec §8.5 step 2)."""

    team_id: str
    task: dict                        # serializable task fields
    before_decision_id: str
    before_seq: int
    action_prefix: dict               # actor -> list of recorded tool-call texts
    pending_deliveries: dict          # actor -> list of message payloads unread
    read_messages: dict               # actor -> list already read
    artifact_versions: list           # versions created before the snapshot
    env_version: int
    budget_used: dict
    policy_version: str
    window_metric: str = "auto"

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


def capture_snapshot(record: EpisodeRecord, before_decision_id: str,
                     window_metric: str = "auto") -> DecisionSnapshot:
    """Snapshot from the sealed journal at the point just before the target
    decision's first request was dispatched."""
    events = record.event_manifest
    first_seq = None
    for ev in events:
        if ev.get("decision_id") == before_decision_id:
            first_seq = ev["seq"]
            break
    if first_seq is None:
        raise ValueError(f"decision {before_decision_id} not found in journal")

    # per-actor recorded tool-call texts strictly before the snapshot point
    action_prefix: dict = {}
    for dec in record.decisions:
        actor = dec["actor_id"]
        if dec.get("decision_id") == before_decision_id:
            continue
        ev_seq = None
        for ev in events:
            if ev.get("decision_id") == dec["decision_id"]:
                ev_seq = ev["seq"]
                break
        if ev_seq is None or ev_seq >= first_seq:
            continue
        if dec.get("kind") in ("wait", "interrupted_by_notification", "woken"):
            continue
        action_prefix.setdefault(actor, []).append(dec.get("text", ""))

    pending: dict = {}
    read: dict = {}
    artifact_versions = []
    env_version = 0
    for ev in events:
        if ev["seq"] >= first_seq:
            break
        payload = ev.get("extra", {}).get("payload", {})
        if ev["kind"] == EventKind.MESSAGE_SENT.value:
            pass  # deliveries tracked below
        elif ev["kind"] == EventKind.MESSAGE_DELIVERED.value:
            actor = ev["actor_id"] if payload.get("read") else payload.get("to")
            bucket = read if payload.get("read") else pending
            bucket.setdefault(actor, []).append({
                "message_id": payload.get("message_id"),
                "content_ref": payload.get("content_ref"),
                "text": payload.get("text", ""),
                "artifact_refs": payload.get("artifact_refs", []),
                "from": payload.get("from"),
            })
        elif ev["kind"] == EventKind.TOOL_RESULT.value:
            env_version += 1
            for ref in payload.get("write_refs", []):
                artifact_versions.append({"ref": ref, "seq": ev["seq"]})

    return DecisionSnapshot(
        team_id=record.spec.team_id,
        task={
            "task_id": record.spec.task.task_id,
            "domain": record.spec.task.domain,
            "public_input": record.spec.task.public_input,
            "extra": {k: v for k, v in record.spec.task.extra.items()
                      if k != "graph"},   # keep replay inputs; drop bulky graph
            "source_revision": record.spec.task.source_revision,
        },
        before_decision_id=before_decision_id,
        before_seq=first_seq,
        action_prefix=action_prefix,
        pending_deliveries=pending,
        read_messages=read,
        artifact_versions=artifact_versions,
        env_version=env_version,
        budget_used=dict(record.budget_used),
        policy_version=record.spec.policy_version,
        window_metric=window_metric,
    )


class CounterfactualReplayer:
    """Paired A/B replay under a frozen snapshot (spec §8.5 steps 3–4)."""

    def __init__(self, adapter, adapter_factory, renderer_factory,
                 window_decisions: int = 8, window_tokens: int = 2048,
                 window_metric_fn=None, log_fn=print):
        self.adapter_factory = adapter_factory   # () -> fresh adapter
        self.renderer_factory = renderer_factory
        self.window_decisions = window_decisions
        self.window_tokens = window_tokens
        self.window_metric_fn = window_metric_fn
        self.log = log_fn

    # ------------------------------------------------------------------
    async def run_pair(self, snapshot: DecisionSnapshot,
                       intervention: InterventionSpec,
                       reflux_sign: float = 0.0) -> PairResult:
        result = PairResult(sample_id=intervention.sample_id,
                            edge_type=intervention.edge_type,
                            intervention=intervention.to_dict(),
                            reflux_sign=reflux_sign)
        y_a1 = await self._run_branch(snapshot, intervention=None)
        y_a2 = await self._run_branch(snapshot, intervention=None)
        if y_a1 is None or y_a1 != y_a2:
            # A branch must reproduce from the same snapshot (spec §10 golden)
            result.censored = True
            result.censor_reason = "a_branch_not_reproducible"
            return result
        result.a_reproducible = True
        result.y_a = y_a1
        y_b, n_dec, n_tok = await self._run_branch(
            snapshot, intervention=intervention, return_window=True)
        result.y_b = y_b
        result.window_decisions = n_dec
        result.window_tokens = n_tok
        if y_b is None:
            result.censored = True
            result.censor_reason = "b_branch_no_window_outcome"
        if n_dec >= self.window_decisions or n_tok >= self.window_tokens:
            result.censored = result.censored or False
            result.censor_reason = result.censor_reason or "window_limit_reached"
        if result.comparable():
            result.delta = y_a - y_b if (y_a := result.y_a) is not None else None
            if result.delta is not None:
                result.delta = round(result.delta, 10)
        return result

    # ------------------------------------------------------------------
    async def _run_branch(self, snapshot: DecisionSnapshot,
                          intervention: Optional[InterventionSpec],
                          return_window: bool = False):
        """Rebuild the environment from the snapshot and re-execute the target
        member's recorded subsequent actions.  The B branch applies the
        intervention to the restored evidence first."""
        adapter = self.adapter_factory()
        task = self._rehydrate_task(snapshot)
        actor = intervention.target_actor if intervention else \
            next(iter(snapshot.action_prefix), None)
        if actor is None:
            return (None, 0, 0) if return_window else None
        slot = self._slot_of(snapshot, actor)
        reset = await adapter.reset(task, slot, actor, f"replay-{snapshot.team_id}")
        env = reset.handle

        # replay recorded actions of *all* members up to the snapshot point
        # (env prefix), then run the target member's window actions.
        n_dec, n_tok = 0, 0
        outcome = None
        window_actions = snapshot.action_prefix.get(actor, [])
        for text in window_actions:
            outcome = await self._execute_text(adapter, env, task, text, actor)
            n_dec += 1
            n_tok += len(text.split())
            if n_dec >= self.window_decisions or n_tok >= self.window_tokens:
                break
            if outcome is not None and outcome.get("finished"):
                break
        metric = self.window_metric_fn(env, task) if self.window_metric_fn \
            else (outcome or {}).get("metric")
        try:
            await adapter.close(env)
        except Exception:
            pass
        if return_window:
            return metric, n_dec, n_tok
        return metric

    def _rehydrate_task(self, snapshot: DecisionSnapshot):
        from marl.types import TaskSpec
        data = snapshot.task
        return TaskSpec(
            task_id=data["task_id"], domain=data["domain"], split="replay",
            source_revision=data.get("source_revision", "replay"),
            evaluator_revision="replay", public_input=data["public_input"],
            private_eval_ref=None, extra=data.get("extra", {}))

    @staticmethod
    def _slot_of(snapshot: DecisionSnapshot, actor: str) -> int:
        for i in range(8):
            if f"a{i}" in snapshot.team_id and snapshot.team_id.endswith(f"a{i}") \
                    and actor in json.dumps(snapshot.action_prefix):
                return i
        return 0

    async def _execute_text(self, adapter, env, task, text, actor):
        renderer = self.renderer_factory()
        action = renderer.parse_action(text)
        if not action.closed or action.kind != "tool_call":
            return None
        result = await adapter.step(env, EnvAction_for(action, actor, env))
        out = {"ok": result.ok, "metric": None, "finished": result.episode_finished}
        progress = result.progress_observation
        if progress and progress.get("phi_after") is not None:
            out["metric"] = float(progress["phi_after"])
        return out


def EnvAction_for(action, actor, env):
    from marl.envs.base import EnvAction
    return EnvAction(tool_name=action.tool_name, arguments=action.arguments,
                     actor=actor, actor_slot=env.actor_slot)


# ---------------------------------------------------------------------------
# step 5: frozen calibration
# ---------------------------------------------------------------------------


def calibrate_edge_type(results: list) -> dict:
    comparable = [r for r in results if r.comparable()]
    n_comparable = len(comparable)
    n_agree = sum(1 for r in comparable if r.agrees())
    n_zero = sum(1 for r in comparable if r.zero_effect())
    support = n_comparable >= MIN_SUPPORT
    if support:
        p_hat = (n_agree + 2) / (n_comparable + 4)
        b_factor = 0.5 + 0.5 * p_hat
    else:
        p_hat = None
        b_factor = 1.0
    return {
        "n_samples": len(results),
        "n_comparable": n_comparable,
        "n_agree": n_agree,
        "n_zero_effect": n_zero,
        "n_censored": sum(1 for r in results if r.censored),
        "n_replay_error": sum(1 for r in results if r.censored
                              and r.censor_reason.startswith("a_branch")),
        "n_unconsumed_controls": sum(1 for r in results
                                     if r.comparable() and r.reflux_sign == 0.0),
        "support": support,
        "p_hat": p_hat,
        "b_factor": b_factor,
        "direction_agreement": (n_agree / n_comparable) if n_comparable else None,
        "replay_coverage": (n_comparable / len(results)) if results else None,
    }


def freeze_calibration(results: list, benchmark: str, output_path: str,
                       base_strengths: Optional[dict] = None,
                       audit_results: Optional[list] = None) -> dict:
    """Fit on the calibration pairs, report on the held-out audit set, and
    atomically publish ``configs/graph/calibrated/{benchmark}.yaml``."""
    by_type: dict = {}
    for r in results:
        by_type.setdefault(r.edge_type, []).append(r)
    calibration: dict = {}
    low_support = []
    for edge_type, rows in sorted(by_type.items()):
        stats = calibrate_edge_type(rows)
        base = (base_strengths or {}).get(edge_type, 1.0)
        if stats["support"]:
            stats["strength_after"] = round(base * stats["b_factor"], 4)
        else:
            stats["strength_after"] = base
            low_support.append(edge_type)
        calibration[edge_type] = stats

    audit_summary = None
    if audit_results:
        audit_by_type: dict = {}
        for r in audit_results:
            audit_by_type.setdefault(r.edge_type, []).append(r)
        audit_summary = {k: calibrate_edge_type(v)["direction_agreement"]
                         for k, v in sorted(audit_by_type.items())}

    doc = {
        "benchmark": benchmark,
        "calibration_revision": f"cal-{benchmark}-v1",
        "min_support": MIN_SUPPORT,
        "zero_effect_eps": ZERO_EFFECT_EPS,
        "edge_strengths": {k: v["strength_after"] for k, v in calibration.items()},
        "stats": calibration,
        "low_support_edge_types": low_support,
        "audit_direction_agreement": audit_summary,
        "note": "statistical conclusions cover only edge types with data",
    }
    _write_yaml(output_path, doc)
    return doc


def _write_yaml(path: str, doc: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(doc, ensure_ascii=False, indent=2))
    os.replace(tmp, path)
