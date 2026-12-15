"""Core data types (spec §3, §3.1).

The record granularity follows the spec table exactly:
TaskSpec / TeamSpec / Event / GenerationChunk / DecisionRecord / EpisodeRecord /
CompleteGroup. Everything downstream (runtime, rollout, training, credit)
consumes only these types plus the five protocol entry points defined in
``marl.runtime``-adjacent modules (``rollout.engine``, ``envs.base``,
``rollout.group_collector``, ``credit.propagate``, ``training.trainer``).
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field, asdict
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Enums / small keys
# ---------------------------------------------------------------------------


class EventKind(str, enum.Enum):
    EPISODE_START = "episode_start"
    MESSAGE_SENT = "message_sent"          # tool effect: member sent a message
    MESSAGE_DELIVERED = "message_delivered"  # reducer committed inbox delivery
    NOTIFICATION = "notification"          # unread-count notice only (no body)
    GENERATION_CHUNK = "generation_chunk"  # one generate() call returned
    TOOL_REQUEST = "tool_request"          # env op dispatched (idempotency key)
    TOOL_RESULT = "tool_result"            # env op returned (env version logged)
    ARTIFACT_WRITTEN = "artifact_written"
    ARTIFACT_READ = "artifact_read"
    SUBMISSION_SEALED = "submission_sealed"
    FINAL_PHASE_ENTERED = "final_phase_entered"
    BUDGET_EXHAUSTED = "budget_exhausted"
    EPISODE_END = "episode_end"


class MemberState(str, enum.Enum):
    READY = "READY"
    GENERATING = "GENERATING"
    WAIT_TOOL = "WAIT_TOOL"
    IDLE = "IDLE"
    FINISHED = "FINISHED"


class FinishReason(str, enum.Enum):
    COMPLETE_ACTION = "complete_action"     # closed tool call / final answer
    LENGTH_CAP = "length_cap"               # chunk token cap reached, no action
    NOTIFICATION = "notification"           # interrupted by unread notification
    BUDGET = "budget"                       # team/actor budget exhausted
    ENGINE_STOP = "engine_stop"             # stop token / EOS from engine
    FINAL_PHASE = "final_phase"


class EpisodeStatus(str, enum.Enum):
    COMPLETED = "completed"                 # analyzable task outcome
    INFRA_FAILED = "infra_failed"           # resample whole group (spec §4.2)
    CANCELLED = "cancelled"


class ErrorClass(str, enum.Enum):
    """Spec §4.2: analyzable task results vs infrastructure failures."""

    OK = "ok"
    BUDGET = "budget"
    GRAMMAR = "grammar"
    INVALID_ACTION = "invalid_action"
    TLE = "tle"
    EXEC_ERROR = "exec_error"
    TIMEOUT = "timeout"
    NO_SUBMISSION = "no_submission"
    # --- infrastructure: whole-group resample, counted as wasted resources
    CONTAINER_START = "container_start"
    MODEL_GATEWAY = "model_gateway"
    LOST_LOGPROB = "lost_logprob"
    MISSING_GRADER = "missing_grader"
    DATA_INTEGRITY = "data_integrity"

    @classmethod
    def is_infra(cls, err: "ErrorClass") -> bool:
        return err in {
            cls.CONTAINER_START,
            cls.MODEL_GATEWAY,
            cls.LOST_LOGPROB,
            cls.MISSING_GRADER,
            cls.DATA_INTEGRITY,
        }


class TerminalMode(str, enum.Enum):
    """Spec §4.2 stopping rules."""

    S3_MAX_FINAL = "s3_max_final"        # s3 aggregation: keep personal finals
    FIRST_ENV_SUCCESS = "first_env_success"  # s3 exploration: exit stops episode
    SINGLE_SUBMIT = "single_submit"      # target benchmarks: seal first legal
    NATIVE_TERMINAL = "native_terminal"  # native terminal also seals a submission


@dataclass(frozen=True)
class DecisionKey:
    """Identity of one decision across a group (episode-scoped decision_id)."""

    team_id: str
    decision_id: str


# ---------------------------------------------------------------------------
# Task / team specs
# ---------------------------------------------------------------------------


@dataclass
class TaskSpec:
    task_id: str
    domain: str                       # s3_aggregation | s3_exploration | webshop | ...
    split: str                        # train | dev | calibration | test
    source_revision: str              # locked data revision (source.lock.json)
    evaluator_revision: str           # locked grader version
    public_input: Any                 # only this is visible to policy prompts
    private_eval_ref: Optional[str]   # resolved only inside the judge service
    extra: dict = field(default_factory=dict)


@dataclass
class ActorSpec:
    """One member of a team: slot, public name, role prompt slot."""

    actor_slot: int
    public_name: str                  # drawn without replacement from 64-name pool
    role: str                         # planner | executor | verifier | general
    prompt_slot: str = "general"      # config key under configs/roles/*.yaml


@dataclass
class TeamSpec:
    run_id: str
    group_id: str
    attempt_index: int
    team_id: str
    policy_version: str
    seed: int
    actor_specs: list
    budget: "BudgetSpec"
    task: Optional[TaskSpec] = None
    communication: bool = True        # E0 disables team-internal messaging
    terminal_mode: TerminalMode = TerminalMode.SINGLE_SUBMIT
    chunk_tokens: int = 512
    request_seed_base: Optional[int] = None


@dataclass
class BudgetSpec:
    """Spec §4.2: fixed team budget B, per-member cap B/N, shared env ops."""

    team_token_budget: int = 12288          # B, includes reserved final tokens
    per_actor_token_budget: Optional[int] = None   # default B / N
    final_answer_reserve: int = 128         # per member, inside B
    team_env_action_budget: int = 120       # native env ops, team-shared
    team_test_exec_budget: Optional[int] = None    # code/test execs, team-shared
    max_tool_requests: int = 120            # messages/artifacts/actions combined

    def per_actor(self, team_size: int) -> int:
        if self.per_actor_token_budget is not None:
            return self.per_actor_token_budget
        return max(1, self.team_token_budget // team_size)


# ---------------------------------------------------------------------------
# Events, chunks, decisions
# ---------------------------------------------------------------------------


@dataclass
class Event:
    team_id: str
    seq: int
    subindex: int
    actor_id: str                     # actor public name / "system"
    decision_id: Optional[str]
    kind: EventKind
    payload_ref: Optional[str]        # sha256 ref into journal blobs, or inline
    env_before: Optional[str]         # env_version before the effect
    env_after: Optional[str]          # env_version after the effect
    wall_time: float
    extra: dict = field(default_factory=dict)

    def order_key(self):
        return (self.seq, self.subindex)


@dataclass
class GenerationRequest:
    request_id: str
    decision_id: str
    actor_id: str
    actor_slot: int
    policy_version: str
    prompt_token_ids: list
    max_new_tokens: int
    sampling: dict                    # temperature/top_p/min_p/seed (spec §5.2)
    visible_refs: list                # refs truly present in this context
    prefix_token_ids_ref: str         # hash of the exact prefix
    seed: int                         # derived per spec §4.1 step 1
    is_continuation: bool = False     # same decision_id continuation chunk


@dataclass
class GenerationChunk:
    request_id: str
    decision_id: str
    actor_id: str
    policy_version: str
    prefix_token_ids_ref: str
    sampled_token_ids: list
    behavior_logprobs: list           # per sampled token, from the engine
    finish_reason: FinishReason
    visible_refs: list
    sampling: dict = field(default_factory=dict)


@dataclass
class DecisionRecord:
    decision_id: str
    actor_id: str
    role: str
    span_ids: list                    # GenerationChunk request_ids in order
    kind: str                         # work | tool_call | message | final_answer | ...
    validated_uses: list              # refs validated against visible_refs
    applied_event_ids: list           # committed (seq, subindex) pairs
    trainable_token_count: int        # only self-generated tokens of this segment
    text: str = ""                    # decoded decision text (for graph/audit)
    actor_slot: int = -1
    team_id: str = ""
    visible_refs: list = field(default_factory=list)


@dataclass
class SealedSubmission:
    """Immutable terminal artifact; native terminal events also produce one."""

    submission_id: str
    team_id: str
    actor_slot: Optional[int]
    kind: str                         # final_answer | program | patch | purchase | path
    payload_ref: str                  # journal blob ref (content hash)
    env_version: Optional[str]        # page/state version validated at seal time
    seq: int                          # event order when sealed
    content: Any = None               # in-memory payload (also journaled)


@dataclass
class ScoreResult:
    official_score: float
    success: bool
    status: str                       # scored | no_submission | infra_failed | ...
    grader_version: str
    detail: dict = field(default_factory=dict)
    error_class: ErrorClass = ErrorClass.OK


@dataclass
class EpisodeRecord:
    spec: TeamSpec
    event_manifest: list              # serialized Event rows
    chunk_manifest: list              # serialized GenerationChunk rows
    decisions: list                   # serialized DecisionRecord rows (dicts)
    submission: Optional[SealedSubmission]
    score: Optional[ScoreResult]
    budget_used: dict                 # tokens / tool calls / env ops / final answers
    status: EpisodeStatus
    error_class: ErrorClass = ErrorClass.OK
    team_generated_tokens: int = 0    # T_g for reward shaping
    journal_dir: Optional[str] = None
    prefixes: dict = field(default_factory=dict)   # prefix ref -> exact token ids

    def chunk_by_request(self, request_id: str) -> Optional[dict]:
        for chunk in self.chunk_manifest:
            if chunk.get("request_id") == request_id:
                return chunk
        return None

    def episode_id(self) -> str:
        return self.spec.team_id


@dataclass
class CompleteGroup:
    task_id: str
    group_id: str
    policy_version: str
    expected_attempts: int
    ordered_episodes: list            # EpisodeRecord, ordered by attempt_index
    wasted_attempts: int = 0          # infra failures / retries, §4.2 accounting

    def rewards(self, token_cost_coef: float = 0.0,
                score_mode: str = "binary") -> list:
        from marl.training.advantages import shaped_reward

        return [
            shaped_reward(ep, token_cost_coef, score_mode)
            for ep in self.ordered_episodes
        ]


# ---------------------------------------------------------------------------
# Training types
# ---------------------------------------------------------------------------


@dataclass
class TokenSpan:
    """One trainable segment: exact prefix + self-generated tokens."""

    team_id: str
    decision_id: str
    actor_id: str
    prefix_token_ids: list
    sampled_token_ids: list
    behavior_logprobs: list
    advantage: float                  # constant per token (spec §5.2)
    token_weight: float               # 1 / (global_team_count * team_valid_tokens)
    policy_version: str
    prefix_token_ids_ref: str = ""


@dataclass
class TrainingBatch:
    spans: list
    group_count: int                  # |B| (teams), incl. zero-valid-token teams
    metadata: dict = field(default_factory=dict)

    def total_trainable_tokens(self) -> int:
        return sum(len(s.sampled_token_ids) for s in self.spans)


@dataclass
class UpdateResult:
    update_index: int
    loss: float
    metrics: dict
    adapter_revision: str
    consumed_group_ids: list


def to_dict(obj: Any) -> Any:
    """Best-effort JSON-safe serialization for journaling."""
    if hasattr(obj, "__dataclass_fields__"):
        return {k: to_dict(v) for k, v in asdict(obj).items()}
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): to_dict(v) for k, v in obj.items()}
    return obj
