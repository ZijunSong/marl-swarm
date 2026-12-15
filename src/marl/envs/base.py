"""Task adapter protocol and shared env plumbing (spec §3, §6).

Five entry interfaces are kept protocol-stable; concrete benchmark adapters
only provide tasks, tools, observations and scoring.  A ``TaskAdapter``'s
native terminal event also produces a ``SealedSubmission``; ordinary env calls
only expose public observations.  Replayability is an optional capability
registered by the adapter.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Optional, Protocol, runtime_checkable

from marl.types import BudgetSpec, ErrorClass, ScoreResult, SealedSubmission, TaskSpec


@dataclass
class EnvHandle:
    """One member's private environment instance."""

    env_id: str
    team_id: str
    actor_slot: int
    adapter_name: str
    env_version: int = 0           # bumped on every state-affecting op
    extra: dict = field(default_factory=dict)


@dataclass
class ResetResult:
    handle: EnvHandle
    observation: str               # private initial observation (rendered later)
    env_version: str = "v0"


@dataclass
class EnvAction:
    tool_name: str
    arguments: dict
    actor: str
    actor_slot: int
    decision_id: Optional[str] = None
    request_id: str = ""           # idempotency / dedup key


@dataclass
class ToolResult:
    ok: bool
    observation: str
    env_version: Optional[str] = None       # env version AFTER the op
    env_version_before: Optional[str] = None
    read_refs: list = field(default_factory=list)    # state/artifact refs read
    write_refs: list = field(default_factory=list)   # state/artifact refs written
    error_class: ErrorClass = ErrorClass.OK
    sealed_submission: Optional[SealedSubmission] = None
    episode_finished: bool = False          # native terminal (exploration exit)
    progress_observation: Optional[dict] = None      # verifiable progress anchor
    stale: bool = False                     # env version mismatch on return


class InfraError(Exception):
    """Container/gateway/grader failures — infrastructure class (spec §4.2)."""


@runtime_checkable
class TaskAdapter(Protocol):
    async def reset(self, task: TaskSpec, actor_slot: int, actor: str,
                    team_id: str) -> ResetResult: ...
    def tool_specs(self) -> tuple: ...
    async def step(self, env: EnvHandle, action: EnvAction) -> ToolResult: ...
    async def score(self, submission: Optional[SealedSubmission]) -> ScoreResult: ...
    async def close(self, env: EnvHandle) -> None: ...


# -- optional capabilities (registered per adapter) --------------------------

class ReplayableAdapter:
    """Snapshot / prefix-replay support for counterfactual replay (spec §8.5)."""

    replayable = True

    async def export_state(self, env: EnvHandle) -> dict:
        raise NotImplementedError

    async def restore_state(self, task: TaskSpec, state: dict) -> EnvHandle:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Standard runtime tools available to every team (spec §8.1)
# ---------------------------------------------------------------------------

RUNTIME_TOOL_SPECS = (
    {"name": "message",
     "description": "Send a message to a teammate by name, or broadcast with to=null.",
     "parameters": {"to": "string|null", "text": "string",
                    "artifact_refs": "string[] (optional, max 4)"},
     "is_env_action": False},
    {"name": "read_messages",
     "description": "Read the earliest unread message bodies (batch up to 16).",
     "parameters": {}, "is_env_action": False},
    {"name": "check_notifications",
     "description": "Return only the unread message count.",
     "parameters": {}, "is_env_action": False},
    {"name": "read_artifact",
     "description": "Read an artifact you hold access credentials for.",
     "parameters": {"artifact_id": "string"}, "is_env_action": False},
)


def runtime_tool_only(name: str) -> bool:
    return name in {t["name"] for t in RUNTIME_TOOL_SPECS}


def make_env_id(team_id: str, actor_slot: int) -> str:
    return f"{team_id}-a{actor_slot}"


def env_version_str(handle: EnvHandle) -> str:
    return f"{handle.env_id}@v{handle.env_version}"
