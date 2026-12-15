"""Asynchronous team episode runtime (spec §4.1).

Implements the member state machine ``READY → GENERATING → WAIT_TOOL / IDLE /
READY / FINISHED``, chunked generation with notification interrupts, per-member
private envs and inboxes, a single reducer committing same-team events in
order, idempotent tool requests keyed by ``event_id`` + ``env_version``, the
silence rule, terminal modes (``s3_max_final`` / ``first_env_success`` /
``single_submit``) and finalization with sealed submissions.

Decision segmentation (spec §4.1 step 4): a generation request that hits its
length cap without a notification or a complete action continues the *same*
``decision_id`` from the real sampled token ids; a notification closes the
current segment (tokens kept, interruption reason recorded), appends a
count-only system notice and starts a new segment; a closed tool call or final
answer commits exactly once.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import random
import time
from dataclasses import dataclass, field
from typing import Optional

from marl.runtime.artifacts import ArtifactStore
from marl.runtime.budgets import BudgetExhausted, BudgetLedger
from marl.runtime.messages import MAX_BATCH_READ, TeamMessageBus
from marl.runtime.renderer import STOP_TOKEN_IDS, ParsedAction, Renderer, render_tool_specs
from marl.envs.base import (EnvAction, InfraError, RUNTIME_TOOL_SPECS, env_version_str)
from marl.types import (DecisionRecord, EpisodeRecord, EpisodeStatus, ErrorClass,
                        Event, EventKind, FinishReason, GenerationChunk,
                        GenerationRequest, MemberState, ScoreResult,
                        SealedSubmission, TeamSpec, TerminalMode, to_dict)

# 64 public names; teams draw without replacement from an independently
# shuffled list (spec §4.1 step 1).
PUBLIC_NAME_POOL = [
    "amber", "basil", "cedar", "delta", "ember", "fable", "glow", "haven",
    "indigo", "jade", "kite", "lumen", "maple", "nova", "opal", "pivot",
    "quill", "raven", "sage", "tide", "umbra", "vivid", "willow", "xenon",
    "yarrow", "zephyr", "acorn", "brisk", "clover", "dune", "echo", "flint",
    "garnet", "harbor", "iris", "juniper", "koala", "lantern", "meadow",
    "nectar", "orbit", "prairie", "quartz", "ripple", "sequoia", "topaz",
    "urchin", "violet", "walnut", "xylo", "yonder", "zinnia", "arbor",
    "orchid",
    "bloom", "cobalt", "drift", "elm", "frost", "gale", "heather", "ivory",
    "jetty", "kelp",
]
assert len(PUBLIC_NAME_POOL) == 64


def assign_team_names(seed: int, team_size: int,
                      roles: Optional[list] = None) -> list:
    """Draw public names without replacement from the 64-name pool with an
    independently shuffled list; role labels attach with a random mapping."""
    rng = random.Random(f"names:{seed}")
    pool = list(PUBLIC_NAME_POOL)
    rng.shuffle(pool)
    names = pool[:team_size]
    if roles and len(roles) == team_size:
        pairs = list(zip(names, roles))
        rng.shuffle(pairs)
        return [{"public_name": n, "role": r} for n, r in pairs]
    return [{"public_name": n, "role": "general"} for n in names]


def derive_request_seed(spec: TeamSpec, actor_slot: int, request_index: int) -> int:
    """request seed = f(seed, task_id, group_index, attempt_index, actor_slot,
    request_index) — spec §4.1 step 1."""
    payload = json.dumps({
        "seed": spec.seed,
        "task_id": spec.task.task_id if spec.task else "",
        "group_index": spec.group_id,
        "attempt_index": spec.attempt_index,
        "actor_slot": actor_slot,
        "request_index": request_index,
    }, sort_keys=True)
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")


class EventReducer:
    """Sequentially commits same-team events; assigns (seq, subindex);
    deduplicates tool-request event ids (idempotency, spec §4.1 step 2)."""

    def __init__(self, team_id: str):
        self.team_id = team_id
        self._seq = 0
        self.events: list = []
        self._seen_event_ids: dict = {}
        self._sub_counter = itertools.count()

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def commit(self, kind: EventKind, actor: str, decision_id: Optional[str],
               payload=None, env_before: Optional[str] = None,
               env_after: Optional[str] = None, event_id: Optional[str] = None,
               wall_time: Optional[float] = None) -> Event:
        if event_id is not None and event_id in self._seen_event_ids:
            return self._seen_event_ids[event_id]
        seq = self.next_seq()
        event = Event(
            team_id=self.team_id,
            seq=seq,
            subindex=0,
            actor_id=actor,
            decision_id=decision_id,
            kind=kind,
            payload_ref=None,
            env_before=env_before,
            env_after=env_after,
            wall_time=wall_time if wall_time is not None else time.time(),
            extra={"payload": payload} if payload is not None else {},
        )
        self.events.append(event)
        if event_id is not None:
            self._seen_event_ids[event_id] = event
        return event


@dataclass
class MemberRuntime:
    slot: int
    name: str
    role: str
    prompt_slot: str
    state: MemberState = MemberState.READY
    context_ids: list = field(default_factory=list)       # exact token stream
    turns: list = field(default_factory=list)             # human-readable audit
    decision_id: Optional[str] = None
    decision_chunks: list = field(default_factory=list)   # request_ids
    decision_token_count: int = 0
    decision_text: str = ""
    request_index: int = 0
    calls_in_decision: int = 0
    personal_submission: Optional[SealedSubmission] = None
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    finished: bool = False
    last_error: ErrorClass = ErrorClass.OK

    def start_decision(self, team_id: str) -> str:
        self.decision_id = f"{team_id}-a{self.slot}-d{self.request_index}"
        self.decision_chunks = []
        self.decision_token_count = 0
        self.decision_text = ""
        self.calls_in_decision = 0
        return self.decision_id


class TeamEpisode:
    """One team attempt over one task (a TeamRunner implementation)."""

    def __init__(self, spec: TeamSpec, adapter, engine, renderer: Renderer,
                 role_prompts: dict, reducer: Optional[EventReducer] = None,
                 max_requests_per_member: int = 256, log_fn=print):
        self.spec = spec
        self.adapter = adapter
        self.engine = engine
        self.renderer = renderer
        self.role_prompts = role_prompts
        self.team_id = spec.team_id
        self.reducer = reducer or EventReducer(self.team_id)
        self.bus = TeamMessageBus(self.team_id,
                                  [a["public_name"] for a in spec.actor_specs],
                                  communication=spec.communication,
                                  reducer=self.reducer)
        self.artifacts = ArtifactStore(self.team_id)
        self.ledger = BudgetLedger(spec.budget, len(spec.actor_specs))
        self.max_requests_per_member = max_requests_per_member
        self.log = log_fn

        self.members: dict = {}
        self.handles: dict = {}
        self.status = EpisodeStatus.COMPLETED
        self.error_class = ErrorClass.OK
        self.final_triggered = False
        self.final_phase_entered = False
        self.frozen_submission: Optional[SealedSubmission] = None
        self.native_finished = False
        self.native_success: Optional[bool] = None
        self._inflight = 0                      # generate or tool ops in flight
        self._state_changed = asyncio.Event()
        self._decisions: dict = {}
        self._request_chunks: dict = {}         # request_id -> GenerationChunk
        self._prefix_store: dict = {}           # prefix ref -> exact token ids
        self._action_counter = itertools.count(1)

    # ------------------------------------------------------------------ setup
    async def setup(self) -> None:
        for actor_spec in self.spec.actor_specs:
            slot = actor_spec["actor_slot"]
            name = actor_spec["public_name"]
            role = actor_spec["role"]
            member = MemberRuntime(slot=slot, name=name, role=role,
                                   prompt_slot=self._prompt_slot(role))
            self.members[name] = member
            reset = await self.adapter.reset(self.spec.task, slot, name, self.team_id)
            self.handles[name] = reset.handle
            self._seed_context(member, reset.observation)
        self.bus.wake_callback = self._on_delivery_wake
        self.reducer.commit(EventKind.EPISODE_START, actor="system",
                            decision_id=None,
                            payload={"task_id": self.spec.task.task_id})

    def _prompt_slot(self, role: str) -> str:
        # homogeneous profile maps every role onto the shared prompt slot
        if self.role_prompts.get("profile") == "homogeneous":
            return "homogeneous"
        return role

    def _seed_context(self, member: MemberRuntime, private_observation: str) -> None:
        sys_prompt = self.role_prompts.get(
            f"{member.prompt_slot}_prompt",
            self.role_prompts.get("general_prompt", ""),
        )
        tok = self.renderer.tokenizer
        sys_ids = tok.encode(
            f"<|im_start|>system\nYou are {member.name} (role: {member.role}). "
            f"{sys_prompt}\n\n{self.renderer.tool_spec_text}<|im_end|>\n")
        task_ids = tok.encode(
            f"<|im_start|>user\n{self.renderer.task_public_text}<|im_end|>\n")
        obs_ids = tok.encode(
            f"<|im_start|>user\n[private_observation] {private_observation}<|im_end|>\n")
        gen_ids = tok.encode("<|im_start|>assistant\n")
        member.context_ids = sys_ids + task_ids + obs_ids + gen_ids
        member.turns = [f"system: {sys_prompt}",
                        f"user: {self.renderer.task_public_text}",
                        f"user: [private_observation] {private_observation}"]
        member.start_decision(self.team_id)

    def _on_delivery_wake(self, actor: str) -> None:
        member = self.members.get(actor)
        if member is None or member.finished:
            return
        if member.state == MemberState.IDLE:
            unread = self.bus.pending_count(actor)
            self._close_decision(member, kind="woken")
            self._append_observation(member, self.renderer.notification_note(unread))
            self.reducer.commit(EventKind.NOTIFICATION, actor="system",
                                decision_id=None, payload={"unread": unread,
                                                           "woke": actor})
            member.state = MemberState.READY
            self._state_changed.set()
        member.wake.set()

    # ------------------------------------------------------- context helpers
    def _append_observation(self, member: MemberRuntime, text: str) -> None:
        """Append a system/tool observation to the exact token stream, then
        open a new decision segment."""
        obs_ids = self.renderer.tokenizer.encode(
            f"<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n")
        member.context_ids.extend(obs_ids)
        member.turns.append(f"user: {text}")
        member.start_decision(self.team_id)

    def _visible_refs_snapshot(self, member: MemberRuntime) -> list:
        """Artifact ids truly present in this member's rendered context."""
        prefix = f"{self.team_id}:"
        refs = set()
        for turn in member.turns:
            for token in turn.replace('"', " ").replace("[", " ").replace("]", " ").split():
                token = token.strip('",')
                if token.startswith(prefix):
                    refs.add(token)
        return sorted(refs)

    def _wake_all(self) -> None:
        for member in self.members.values():
            member.wake.set()
        self._state_changed.set()

    # ------------------------------------------------------------ main loop
    async def run(self) -> EpisodeRecord:
        # Direct callers may skip setup(); TeamRunner always calls it first,
        # and the guard below is a no-op when members already exist.  Without
        # this, run() with zero members deterministically deadlocks (the
        # supervisor waits on a state change no member loop will ever make).
        if not self.members:
            await self.setup()
        try:
            member_loops = [asyncio.create_task(self._member_loop(m))
                            for m in self.members.values()]
            supervisor = asyncio.create_task(self._supervisor())
            await asyncio.gather(supervisor, *member_loops, return_exceptions=True)
        except InfraError as exc:
            self.status = EpisodeStatus.INFRA_FAILED
            self.error_class = ErrorClass.MODEL_GATEWAY
            self.log(f"[{self.team_id}] infra failure: {exc}")
        except Exception as exc:  # defensive: classify as infra, group resampled
            self.status = EpisodeStatus.INFRA_FAILED
            self.error_class = ErrorClass.DATA_INTEGRITY
            self.log(f"[{self.team_id}] unexpected failure: "
                     f"{type(exc).__name__}: {exc}")
        return await self._finalize()

    async def _supervisor(self) -> None:
        """Silence rule (spec §4.1 step 5): only when no runnable member, no
        in-flight request/tool, and no pending notifications."""
        while True:
            await self._state_changed.wait()
            self._state_changed.clear()
            await asyncio.sleep(0)
            if self.final_triggered:
                return
            runnable = any(
                m.state in (MemberState.GENERATING, MemberState.WAIT_TOOL,
                            MemberState.READY) and not m.finished
                for m in self.members.values())
            pending = any(self.bus.pending_count(m.name) > 0
                          for m in self.members.values()
                          if not m.finished and m.state != MemberState.IDLE)
            if self._inflight == 0 and not runnable and not pending:
                await self._on_team_silence()
                if self.final_triggered:
                    return
                # S3_MAX_FINAL: entering the final phase is not the end —
                # keep watching until members conclude (or the second
                # silence declares the team done).  Returning here would
                # strand IDLE members with no watcher (deterministic hang).
                continue

    async def _on_team_silence(self) -> None:
        if (self.spec.terminal_mode == TerminalMode.S3_MAX_FINAL
                and not self.final_phase_entered):
            await self._enter_final_phase()
            return
        self.final_triggered = True
        self._wake_all()

    # -------------------------------------------------------- member loop
    async def _member_loop(self, member: MemberRuntime) -> None:
        try:
            while not member.finished and not self.final_triggered:
                if member.state == MemberState.IDLE:
                    member.wake.clear()
                    self._state_changed.set()
                    await member.wake.wait()
                    continue
                if member.state == MemberState.READY:
                    await self._step_generation(member)
                await asyncio.sleep(0)
        except BudgetExhausted:
            member.finished = True
            member.last_error = ErrorClass.BUDGET
            self._close_decision(member, kind="budget_stopped")
            self.reducer.commit(EventKind.BUDGET_EXHAUSTED, actor=member.name,
                                decision_id=None, payload={"scope": "budget"})
        except InfraError as exc:
            member.finished = True
            self.status = EpisodeStatus.INFRA_FAILED
            self.error_class = ErrorClass.MODEL_GATEWAY
            self._wake_all()
        except Exception as exc:
            member.finished = True
            self.status = EpisodeStatus.INFRA_FAILED
            self.error_class = ErrorClass.DATA_INTEGRITY
            self.reducer.commit(EventKind.EPISODE_END, actor="system",
                                decision_id=None,
                                payload={"error": f"{type(exc).__name__}: {exc}"})
            self._wake_all()

    async def _step_generation(self, member: MemberRuntime) -> None:
        """One generate() call for this member."""
        if member.request_index >= self.max_requests_per_member:
            member.finished = True
            self._state_changed.set()
            return
        final_answer = self.final_phase_entered
        max_new = self.spec.chunk_tokens
        reserve = self.ledger.reserve_generation(member.name, max_new,
                                                 final_answer=final_answer)
        member.state = MemberState.GENERATING
        self._inflight += 1
        try:
            request = self._build_request(member, max_new)
            chunk = await self.engine.generate(request)
        finally:
            self._inflight -= 1
        self.ledger.settle(reserve, actual=len(chunk.sampled_token_ids))
        member.request_index += 1

        self.reducer.commit(
            EventKind.GENERATION_CHUNK, actor=member.name,
            decision_id=request.decision_id,
            payload={"request_id": request.request_id,
                     "n_tokens": len(chunk.sampled_token_ids),
                     "finish_reason": chunk.finish_reason.value})
        self._request_chunks[request.request_id] = chunk
        member.context_ids.extend(chunk.sampled_token_ids)
        member.decision_chunks.append(request.request_id)
        member.decision_token_count += len(chunk.sampled_token_ids)
        member.decision_text += self.renderer.tokenizer.decode(chunk.sampled_token_ids)
        member.decision_id = request.decision_id

        unread = self.bus.drain_notifications(member.name)
        action = self.renderer.parse_action(member.decision_text)

        if action.closed:
            member.state = MemberState.READY
            await self._apply_action(member, action)
            if unread > 0 and not member.finished and not self.final_triggered:
                self._append_observation(
                    member, self.renderer.notification_note(unread))
                self.reducer.commit(EventKind.NOTIFICATION, actor="system",
                                    decision_id=None, payload={"unread": unread})
            self._state_changed.set()
            return
        if unread > 0:
            # interrupt: keep sampled tokens + interruption reason, count-only
            # notice, next segment decision_id (spec §4.1 step 4)
            self._close_decision(member, kind="interrupted_by_notification")
            self._append_observation(member, self.renderer.notification_note(unread))
            self.reducer.commit(EventKind.NOTIFICATION, actor="system",
                                decision_id=None, payload={"unread": unread})
            member.state = MemberState.READY
            self._state_changed.set()
            return
        if chunk.finish_reason == FinishReason.LENGTH_CAP:
            # continue the same decision from the real sampled token prefix
            member.state = MemberState.READY
            self._state_changed.set()
            return
        if chunk.finish_reason == FinishReason.ENGINE_STOP:
            # natural end without tool call or submission -> IDLE
            self._close_decision(member, kind="wait")
            member.state = MemberState.IDLE
            self._state_changed.set()
            return
        member.finished = True
        self._state_changed.set()

    def _build_request(self, member: MemberRuntime, max_new: int) -> GenerationRequest:
        request_id = f"{self.team_id}-a{member.slot}-r{member.request_index}"
        seed = derive_request_seed(self.spec, member.slot, member.request_index)
        prefix_ref = "sha256:" + hashlib.sha256(
            json.dumps(member.context_ids).encode()).hexdigest()[:16]
        self._prefix_store[prefix_ref] = list(member.context_ids)
        return GenerationRequest(
            request_id=request_id,
            decision_id=member.decision_id,
            actor_id=member.name,
            actor_slot=member.slot,
            policy_version=self.spec.policy_version,
            prompt_token_ids=list(member.context_ids),
            max_new_tokens=max_new,
            sampling={
                "temperature": 1.0, "top_p": 1.0, "min_p": 0.0, "top_k": -1,
                "seed": seed, "stop_token_ids": list(STOP_TOKEN_IDS),
                "max_new_tokens": max_new,
            },
            visible_refs=self._visible_refs_snapshot(member),
            prefix_token_ids_ref=prefix_ref,
            seed=seed,
            is_continuation=member.decision_token_count > 0,
        )

    # ------------------------------------------------------- action dispatch
    async def _apply_action(self, member: MemberRuntime, action: ParsedAction) -> None:
        if action.kind == "final_answer":
            await self._handle_final_answer(member, action)
        elif action.kind == "tool_call":
            await self._handle_tool_call(member, action)

    def _close_decision(self, member: MemberRuntime, kind: str,
                        validated_uses: Optional[list] = None) -> Optional[str]:
        """Commit the decision record once, then open the next segment."""
        closed_id = member.decision_id
        if closed_id is None or closed_id in self._decisions:
            return closed_id
        record = DecisionRecord(
            decision_id=closed_id,
            actor_id=member.name,
            role=member.role,
            span_ids=list(member.decision_chunks),
            kind=kind,
            validated_uses=list(validated_uses or []),
            applied_event_ids=[],
            trainable_token_count=member.decision_token_count,
            text=member.decision_text,
            actor_slot=member.slot,
            team_id=self.team_id,
            visible_refs=self._visible_refs_snapshot(member),
        )
        self._decisions[closed_id] = record
        member.start_decision(self.team_id)
        return closed_id

    def _validate_uses(self, member: MemberRuntime, arguments: dict) -> list:
        """Declared ``uses`` validated against refs truly visible in this
        request's context (spec §8.1: max 4; §8.2: post-hoc deps rejected)."""
        declared = list(arguments.get("artifact_refs", []))[:4]
        visible = set(self._visible_refs_snapshot(member))
        return [r for r in declared
                if r in visible and self.artifacts.exists(r)]

    async def _handle_tool_call(self, member: MemberRuntime, action: ParsedAction) -> None:
        name = action.tool_name
        args = action.arguments
        uses = self._validate_uses(member, args)

        if not self.ledger.can_afford("tool_request", member.name):
            self._close_decision(member, kind="tool_call", validated_uses=uses)
            self._append_observation(
                member, self.renderer.render_tool_error("tool request budget exhausted"))
            member.finished = True
            return

        event_id = f"{member.decision_id}:{member.calls_in_decision}:{name}"
        member.calls_in_decision += 1
        # message / read ops consume the same tool-request budget as env
        # actions ("messages/artifacts/actions combined"), so they get the
        # same TOOL_REQUEST/TOOL_RESULT audit pair (derived ids: the
        # MESSAGE_SENT / MESSAGE_DELIVERED rows keep their own event ids).
        if name in ("message", "read_messages", "check_notifications",
                    "read_artifact"):
            self.reducer.commit(
                EventKind.TOOL_REQUEST, actor=member.name,
                decision_id=member.decision_id,
                payload={"tool": name, "event_id": f"{event_id}:request"},
                event_id=f"{event_id}:request")
        handle = self.handles.get(member.name)
        env_before = env_version_str(handle) if handle else None

        try:
            if name == "message":
                await self._tool_message(member, args, event_id, uses)
            elif name == "read_messages":
                await self._tool_read_messages(member, event_id, uses)
            elif name == "check_notifications":
                res = self.ledger.reserve_tool_request(member.name)
                count = self.bus.check_notifications(member.name)
                self.ledger.settle(res)
                self.reducer.commit(
                    EventKind.TOOL_RESULT, actor=member.name,
                    decision_id=member.decision_id,
                    payload={"tool": name, "unread": count},
                    event_id=f"{event_id}:result")
                self._close_decision(member, kind=name, validated_uses=uses)
                self._append_observation(member, f"[notifications] unread_count={count}")
            elif name == "read_artifact":
                await self._tool_read_artifact(member, args, uses)
            else:
                await self._tool_env(member, name, args, event_id, env_before, uses)
        except BudgetExhausted:
            self._close_decision(member, kind=name, validated_uses=uses)
            self._append_observation(
                member, self.renderer.render_tool_error("budget exhausted"))

    async def _tool_message(self, member: MemberRuntime, args: dict,
                            event_id: str, uses: list) -> None:
        res = self.ledger.reserve_tool_request(member.name)
        to = args.get("to")
        text = str(args.get("text", ""))
        refs = list(args.get("artifact_refs", []))[:4]
        msg, delivered = self.bus.send(member.name, to, text, artifact_refs=refs)
        self.ledger.settle(res, deliveries=len(delivered))
        self.reducer.commit(
            EventKind.MESSAGE_SENT, actor=member.name,
            decision_id=member.decision_id, payload={
                "message_id": msg.message_id if msg else None,
                "content_ref": msg.content_ref if msg else None,
                "to": to, "deliveries": delivered,
                "artifact_refs": refs, "text": text[:4000],
            }, event_id=event_id)
        for recipient in delivered:
            self.reducer.commit(
                EventKind.MESSAGE_DELIVERED, actor="system",
                decision_id=member.decision_id,
                payload={"to": recipient, "from": member.name, "read": False,
                         "message_id": msg.message_id if msg else None,
                         "content_ref": msg.content_ref if msg else None,
                         "artifact_refs": refs})
        self.reducer.commit(
            EventKind.TOOL_RESULT, actor=member.name,
            decision_id=member.decision_id,
            payload={"tool": "message", "delivered": len(delivered)},
            event_id=f"{event_id}:result")
        self._close_decision(member, kind="message", validated_uses=uses)
        self._append_observation(member, f"[message_sent] delivered_to={delivered}")

    async def _tool_read_messages(self, member: MemberRuntime, event_id: str,
                                  uses: list) -> None:
        res = self.ledger.reserve_tool_request(member.name)
        batch = self.bus.read_messages(member.name, MAX_BATCH_READ)
        self.ledger.settle(res)
        for msg in batch:
            for ref in msg.artifact_refs:
                self.artifacts.grant(ref, member.name)
            self.reducer.commit(
                EventKind.MESSAGE_DELIVERED, actor=member.name,
                decision_id=member.decision_id,
                payload={"read": True, "from": msg.from_actor,
                         "message_id": msg.message_id,
                         "content_ref": msg.content_ref,
                         "text": msg.text[:4000],
                         "artifact_refs": msg.artifact_refs},
                event_id=f"{event_id}:read:{msg.message_id}")
        obs = (self.renderer.render_message_bodies(batch)
               if batch else "[messages] no unread messages")
        self.reducer.commit(
            EventKind.TOOL_RESULT, actor=member.name,
            decision_id=member.decision_id,
            payload={"tool": "read_messages", "n_read": len(batch)},
            event_id=f"{event_id}:result")
        self._close_decision(member, kind="read_messages", validated_uses=uses)
        self._append_observation(member, obs)

    async def _tool_read_artifact(self, member: MemberRuntime, args: dict,
                                  uses: list) -> None:
        res = self.ledger.reserve_tool_request(member.name)
        artifact_id = str(args.get("artifact_id", ""))
        version = self.artifacts.get(artifact_id)
        if version is None:
            self.ledger.settle(res)
            self.reducer.commit(
                EventKind.TOOL_RESULT, actor=member.name,
                decision_id=member.decision_id,
                payload={"tool": "read_artifact", "artifact_id": artifact_id,
                         "found": False},
                event_id=f"{event_id}:result")
            self._close_decision(member, kind="read_artifact", validated_uses=uses)
            self._append_observation(
                member, self.renderer.render_tool_error(f"unknown artifact: {artifact_id}"))
            return
        row = self.artifacts.read(artifact_id, member.name,
                                  seq=self.reducer.next_seq())
        self.ledger.settle(res)
        if row is None:
            obs = self.renderer.render_tool_error(
                f"no access credential for {artifact_id}")
            self.reducer.commit(EventKind.ARTIFACT_READ, actor=member.name,
                                decision_id=member.decision_id,
                                payload={"artifact_id": artifact_id, "denied": True})
        else:
            content = json.dumps(version.content, ensure_ascii=False)
            if len(content) > 4000:
                content = content[:4000] + "…"
            obs = f"[artifact {artifact_id}] {content}"
            self.reducer.commit(EventKind.ARTIFACT_READ, actor=member.name,
                                decision_id=member.decision_id,
                                payload={"artifact_id": artifact_id, "denied": False})
        self.reducer.commit(
            EventKind.TOOL_RESULT, actor=member.name,
            decision_id=member.decision_id,
            payload={"tool": "read_artifact", "artifact_id": artifact_id,
                     "found": True, "granted": row is not None},
            event_id=f"{event_id}:result")
        self._close_decision(member, kind="read_artifact", validated_uses=uses)
        self._append_observation(member, obs)

    async def _tool_env(self, member: MemberRuntime, name: str, args: dict,
                        event_id: str, env_before: Optional[str], uses: list) -> None:
        tool_spec = self._find_tool_spec(name)
        is_env = bool(tool_spec and tool_spec.get("is_env_action"))
        is_test = bool(tool_spec and tool_spec.get("is_test_exec"))
        if is_env and not self.ledger.can_afford("env_action", member.name):
            self._close_decision(member, kind=name, validated_uses=uses)
            self._append_observation(
                member, self.renderer.render_tool_error("env action budget exhausted"))
            return
        if is_test and not self.ledger.can_afford("test_exec", member.name):
            self._close_decision(member, kind=name, validated_uses=uses)
            self._append_observation(
                member, self.renderer.render_tool_error("test execution budget exhausted"))
            return

        res = self.ledger.reserve_tool_request(member.name)
        member.state = MemberState.WAIT_TOOL
        self._inflight += 1
        try:
            action = EnvAction(tool_name=name, arguments=args, actor=member.name,
                               actor_slot=member.slot, decision_id=member.decision_id,
                               request_id=event_id)
            handle = self.handles[member.name]
            expected = env_version_str(handle)
            result = await self.adapter.step(handle, action)
            if getattr(result, "stale", False):
                # reject stale returns via env_version check (spec §4.1 step 2)
                self.ledger.settle(res)
                self._close_decision(member, kind=name, validated_uses=uses)
                self._append_observation(
                    member, self.renderer.render_tool_error("stale env return rejected"))
                member.state = MemberState.READY
                return
        finally:
            self._inflight -= 1
        self.ledger.settle(res, env_actions=1 if is_env else 0,
                           test_execs=1 if is_test else 0)
        if result.env_version is not None and handle is not None:
            handle.env_version += 1
        after = result.env_version or (env_version_str(handle) if handle else None)
        self.reducer.commit(
            EventKind.TOOL_REQUEST, actor=member.name,
            decision_id=member.decision_id, payload={
                "tool": name, "arguments": args, "event_id": event_id,
                "expected_env_version": expected,
            }, env_before=env_before, event_id=event_id)
        self.reducer.commit(
            EventKind.TOOL_RESULT, actor=member.name,
            decision_id=member.decision_id, payload={
                "tool": name, "ok": result.ok,
                "observation": result.observation[:4000],
                "read_refs": result.read_refs, "write_refs": result.write_refs,
                "error_class": result.error_class.value,
                "progress_observation": result.progress_observation,
                "episode_finished": result.episode_finished,
            }, env_before=env_before, env_after=after)
        self._close_decision(member, kind=name, validated_uses=uses)
        obs = (self.renderer.render_tool_result(result.observation, after)
               if result.ok else self.renderer.render_tool_error(result.observation))
        self._append_observation(member, obs)
        if result.sealed_submission is not None:
            self._register_sealed(member, result.sealed_submission)
        if result.episode_finished:
            self.native_finished = True
            self.native_success = True
            self.final_triggered = True
            self._wake_all()
        member.state = MemberState.READY
        self._state_changed.set()

    def _find_tool_spec(self, name: str) -> Optional[dict]:
        for spec in self.adapter.tool_specs():
            if isinstance(spec, dict) and spec.get("name") == name:
                return spec
        return None

    def _register_sealed(self, member: MemberRuntime, submission: SealedSubmission) -> None:
        submission.team_id = self.team_id
        submission.seq = self.reducer.next_seq()
        self.reducer.commit(
            EventKind.SUBMISSION_SEALED, actor=member.name,
            decision_id=member.decision_id,
            payload={"submission_id": submission.submission_id,
                     "kind": submission.kind,
                     "payload_ref": submission.payload_ref,
                     "env_version": submission.env_version})
        member.personal_submission = submission
        member.finished = True
        member.state = MemberState.FINISHED
        if self.frozen_submission is None:
            self.frozen_submission = submission
        if self.spec.terminal_mode in (TerminalMode.SINGLE_SUBMIT,
                                       TerminalMode.NATIVE_TERMINAL):
            # freeze submission; stop dispatching new requests (spec §4.1 step 5)
            self.final_triggered = True
            self._wake_all()

    async def _handle_final_answer(self, member: MemberRuntime, action: ParsedAction) -> None:
        payload = action.payload
        submission = SealedSubmission(
            submission_id=f"{self.team_id}-sub-a{member.slot}-{member.request_index}",
            team_id=self.team_id,
            actor_slot=member.slot,
            kind="final_answer",
            payload_ref="sha256:" + hashlib.sha256(
                json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16],
            env_version=env_version_str(self.handles[member.name]),
            seq=self.reducer.next_seq(),
            content=payload,
        )
        self._close_decision(member, kind="final_answer")
        self.reducer.commit(
            EventKind.SUBMISSION_SEALED, actor=member.name,
            decision_id=None,
            payload={"submission_id": submission.submission_id,
                     "kind": "final_answer", "payload": str(payload)[:2000]})
        if self.spec.terminal_mode == TerminalMode.S3_MAX_FINAL:
            # personal answers retained after the personal episode ends (§2.1)
            member.personal_submission = submission
            member.finished = True
            member.state = MemberState.FINISHED
            if self.frozen_submission is None:
                self.frozen_submission = submission
            self._state_changed.set()
        else:
            self._register_sealed(member, submission)

    # ------------------------------------------------------- final phase
    async def _enter_final_phase(self) -> None:
        """s3_max_final: ask each non-submitter exactly once more for a final
        answer (spec §2.1 交互语义), from the reserved final-answer budget."""
        self.final_phase_entered = True
        self.reducer.commit(EventKind.FINAL_PHASE_ENTERED, actor="system",
                            decision_id=None, payload={})
        pending = [m for m in self.members.values()
                   if not m.finished and m.personal_submission is None]
        for member in pending:
            self._append_observation(member, self.renderer.render_final_phase_note())
            try:
                reserve = self.ledger.reserve_generation(
                    member.name,
                    max(self.spec.budget.final_answer_reserve, 32),
                    final_answer=True)
                self._inflight += 1
                try:
                    request = self._build_request(member, reserve.reserved)
                    chunk = await self.engine.generate(request)
                finally:
                    self._inflight -= 1
                self.ledger.settle(reserve, actual=len(chunk.sampled_token_ids))
                member.request_index += 1
                member.context_ids.extend(chunk.sampled_token_ids)
                member.decision_chunks.append(request.request_id)
                member.decision_token_count += len(chunk.sampled_token_ids)
                member.decision_text += self.renderer.tokenizer.decode(
                    chunk.sampled_token_ids)
                member.decision_id = request.decision_id
                self.reducer.commit(
                    EventKind.GENERATION_CHUNK, actor=member.name,
                    decision_id=request.decision_id,
                    payload={"request_id": request.request_id, "phase": "final"})
                self._request_chunks[request.request_id] = chunk
                action = self.renderer.parse_action(member.decision_text)
                if action.closed and action.kind == "final_answer":
                    await self._handle_final_answer(member, action)
                else:
                    self._close_decision(member, kind="final_phase_no_answer")
                    member.finished = True
                    member.state = MemberState.FINISHED
                    member.last_error = ErrorClass.NO_SUBMISSION
            except BudgetExhausted:
                self._close_decision(member, kind="final_phase_budget")
                member.finished = True
                member.state = MemberState.FINISHED
                member.last_error = ErrorClass.BUDGET
        self.final_triggered = True
        self._wake_all()

    # ------------------------------------------------------------ finalize
    async def _finalize(self) -> None:
        wasted = self.ledger.abandon_inflight()
        for member in self.members.values():
            self.bus.mark_all_read_for_finish(member.name)
        for handle in self.handles.values():
            try:
                await self.adapter.close(handle)
            except Exception:
                pass

        submission = self.frozen_submission
        if (self.spec.terminal_mode == TerminalMode.S3_MAX_FINAL
                and submission is not None
                and submission.kind == "final_answer"):
            # merge retained personal answers into one team submission
            answers = []
            for member in self.members.values():
                if member.personal_submission is not None:
                    answers.append({
                        "actor_slot": member.slot,
                        "answer": member.personal_submission.content,
                    })
            submission = SealedSubmission(
                submission_id=f"{self.team_id}-team-final",
                team_id=self.team_id, actor_slot=None,
                kind="team_final_answers",
                payload_ref="sha256:" + hashlib.sha256(
                    json.dumps(answers, sort_keys=True).encode()).hexdigest()[:16],
                env_version=None, seq=self.reducer.next_seq(),
                content=answers,
            )
        elif (submission is None and self.native_finished
              and self.spec.terminal_mode == TerminalMode.FIRST_ENV_SUCCESS):
            submission = SealedSubmission(
                submission_id=f"{self.team_id}-native-terminal",
                team_id=self.team_id, actor_slot=None,
                kind="native_terminal",
                payload_ref="sha256:" + hashlib.sha256(
                    json.dumps({"success": self.native_success}).encode()).hexdigest()[:16],
                env_version=None, seq=self.reducer.next_seq(),
                content={"success": self.native_success},
            )

        if self.status == EpisodeStatus.INFRA_FAILED:
            score = ScoreResult(official_score=0.0, success=False,
                                status="infra_failed", grader_version="none",
                                error_class=self.error_class)
        else:
            try:
                score = await self.adapter.score(submission)
            except InfraError as exc:
                self.status = EpisodeStatus.INFRA_FAILED
                self.error_class = ErrorClass.MISSING_GRADER
                score = ScoreResult(official_score=0.0, success=False,
                                    status="infra_failed", grader_version="none",
                                    error_class=self.error_class, detail={"error": str(exc)})
            if score.error_class and ErrorClass.is_infra(score.error_class):
                self.status = EpisodeStatus.INFRA_FAILED

        self.reducer.commit(EventKind.EPISODE_END, actor="system", decision_id=None,
                            payload={"status": self.status.value,
                                     "score_status": score.status})
        return EpisodeRecord(
            spec=self.spec,
            event_manifest=to_dict(self.reducer.events),
            chunk_manifest=to_dict(list(self._request_chunks.values())),
            # sealed-journal rows: serialized DecisionRecord dicts (the credit
            # pipeline and replay consume dict rows; batch rebuilds spans from
            # the same rows)
            decisions=[to_dict(d) for d in self._decisions.values()],
            submission=submission,
            score=score,
            budget_used={**self.ledger.as_dict()},
            status=self.status,
            error_class=self.error_class,
            team_generated_tokens=self.ledger.usage.generated_tokens,
            prefixes=self._prefix_store,
        )


class TeamRunner:
    """Builds and runs team episodes (the TeamRunner protocol entry point)."""

    def __init__(self, adapter, engine, tokenizer, run_config: dict, log_fn=print):
        self.adapter = adapter
        self.engine = engine
        self.tokenizer = tokenizer
        self.run_config = run_config
        self.log = log_fn

    async def run(self, spec: TeamSpec) -> EpisodeRecord:
        # runtime-side annotation: adapters need the configured team size to
        # partition private state; never surfaced into policy-visible input.
        spec.task.extra["team_size"] = len(spec.actor_specs)
        role_prompts = self.run_config.get("role_prompts", {})
        tool_spec_text = render_tool_specs(
            self.adapter.tool_specs(), extra_tools=RUNTIME_TOOL_SPECS)
        public_input = spec.task.public_input
        task_public_text = public_input if isinstance(public_input, str) \
            else json.dumps(public_input, ensure_ascii=False)
        renderer = Renderer(
            tokenizer=self.tokenizer,
            system_prompt="",
            tool_spec_text=tool_spec_text,
            task_public_text=task_public_text,
            protocol=self.run_config.get("action_protocol", "structured_tools"),
            context_limit=self.run_config.get("context_limit", 32768),
        )
        episode = TeamEpisode(spec, self.adapter, self.engine, renderer,
                              role_prompts=role_prompts, log_fn=self.log)
        await episode.setup()
        return await episode.run()
