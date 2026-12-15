"""s³ decentralized exploration (tree room search) task (spec §2.1).

- Branching 3, corridor length 10, depth 3 → 391 rooms; depth 2 → 121 rooms.
  Construction: a rooted tree of junction rooms where every tree edge is a
  corridor of ``corridor_length`` rooms whose last room is the child junction.
  rooms = 1 + edges * corridor_length.
- ``look()`` shows the current room id and the sorted door ids (same map,
  start and door order for all members; positions are independent).
- ``move(room)`` accepts only moves to adjacent rooms; the episode stops with
  success as soon as any member moves onto the true exit room
  (``first_env_success``).
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field

from marl.envs.base import (EnvAction, EnvHandle, ErrorClass, ResetResult,
                            ScoreResult, SealedSubmission, ToolResult)
from marl.types import TaskSpec


def build_room_graph(seed: str, branching: int = 3, corridor_length: int = 10,
                     depth: int = 3) -> dict:
    """Deterministic room graph.  Returns adjacency, start and exit room."""
    rng = random.Random(f"exploration:{seed}")
    adjacency: dict = {}
    next_room = 1
    start = 0
    adjacency[start] = set()

    frontier = [start]
    for level in range(depth):
        new_frontier = []
        for node in frontier:
            for _ in range(branching):
                prev = node
                for _ in range(corridor_length):
                    room = next_room
                    next_room += 1
                    adjacency[prev].add(room)
                    adjacency[room] = {prev}
                    prev = room
                new_frontier.append(prev)   # corridor end = child junction
        frontier = new_frontier
    # leaves = corridor-end rooms with exactly one door that are tree leaves
    leaves = [r for r, doors in adjacency.items() if len(doors) == 1 and r != start]
    exit_room = rng.choice(sorted(leaves))
    return {"adjacency": {r: sorted(d) for r, d in adjacency.items()},
            "start": start, "exit": exit_room,
            "n_rooms": len(adjacency)}


def generate_task(task_id: str, seed: int, depth: int = 3, branching: int = 3,
                  corridor_length: int = 10, split: str = "train") -> TaskSpec:
    graph = build_room_graph(f"{task_id}:{seed}", branching, corridor_length, depth)
    public_input = {
        "task": "exploration",
        "depth": depth,
        "branching": branching,
        "corridor_length": corridor_length,
        "instruction": ("Explore the room graph with look() and move(room). "
                        "One true exit room exists; coordinate with teammates "
                        "to cover branches and avoid re-checking reported "
                        "dead ends. Reaching the true exit ends the episode."),
    }
    return TaskSpec(
        task_id=task_id,
        domain="s3_exploration",
        split=split,
        source_revision=f"s3-exploration-fixture-v1-d{depth}",
        evaluator_revision="s3-exploration-grader-v1",
        public_input=public_input,
        private_eval_ref=f"exploration:{task_id}:exit",
        extra={"graph": graph["adjacency"], "start": graph["start"],
               "exit": graph["exit"], "n_rooms": graph["n_rooms"]},
    )


def expert_path(task: TaskSpec) -> list:
    """Shortest room path start -> exit (offline demos only, spec §2.1)."""
    from collections import deque
    graph_adj = task.extra["graph"]
    start, exit_room = task.extra["start"], task.extra["exit"]
    queue = deque([start])
    parent = {start: None}
    while queue:
        node = queue.popleft()
        if node == exit_room:
            break
        for nxt in graph_adj[node]:
            if nxt not in parent:
                parent[nxt] = node
                queue.append(nxt)
    path, node = [], exit_room
    while node is not None:
        path.append(node)
        node = parent.get(node)
    return list(reversed(path))


@dataclass
class ExplorationAdapter:
    evaluator_revision: str = "s3-exploration-grader-v1"

    def __post_init__(self):
        self._graphs: dict = {}
        self._positions: dict = {}
        self._solved: dict = {}

    # -- lifecycle -----------------------------------------------------------
    async def reset(self, task: TaskSpec, actor_slot: int, actor: str,
                    team_id: str) -> ResetResult:
        graph = (self._graphs.get(team_id)
                 or {"adjacency": task.extra["graph"],
                     "start": task.extra["start"], "exit": task.extra["exit"]})
        self._graphs[team_id] = graph
        self._positions[(team_id, actor_slot)] = graph["start"]
        self._solved.setdefault(team_id, False)
        observation = self._render_look(team_id, actor_slot)
        handle = EnvHandle(env_id=f"{team_id}-a{actor_slot}-exp",
                           team_id=team_id, actor_slot=actor_slot,
                           adapter_name="exploration")
        return ResetResult(handle=handle, observation=observation, env_version="v0")

    def tool_specs(self) -> tuple:
        return (
            {"name": "look",
             "description": "Observe the current room id and door ids.",
             "parameters": {}, "is_env_action": True},
            {"name": "move",
             "description": "Move to an adjacent room by id.",
             "parameters": {"room": "int"}, "is_env_action": True},
        )

    # -- helpers -------------------------------------------------------------
    def expert_path(self, task: TaskSpec) -> list:
        return expert_path(task)

    def _render_look(self, team_id: str, actor_slot: int) -> str:
        pos = self._positions[(team_id, actor_slot)]
        graph = self._graphs[team_id]
        doors = graph["adjacency"][pos]
        exit_note = " This room is an exit." if pos == graph["exit"] else ""
        return f"room_{pos} doors: {doors}.{exit_note}"

    # -- step ----------------------------------------------------------------
    async def step(self, env: EnvHandle, action: EnvAction) -> ToolResult:
        team_id, slot = env.team_id, env.actor_slot
        if team_id in self._solved and self._solved[team_id]:
            return ToolResult(ok=False, observation="episode already finished",
                              error_class=ErrorClass.INVALID_ACTION)
        graph = self._graphs[team_id]
        pos = self._positions[(team_id, slot)]
        before = f"exp@{pos}"

        if action.tool_name == "look":
            return ToolResult(ok=True, observation=self._render_look(team_id, slot),
                              env_version="v1", env_version_before=before,
                              read_refs=[f"state:room_{pos}"])

        if action.tool_name == "move":
            target = action.arguments.get("room")
            try:
                target = int(target)
            except (TypeError, ValueError):
                return ToolResult(ok=False, observation=f"invalid room id: {target}",
                                  error_class=ErrorClass.INVALID_ACTION)
            if target not in graph["adjacency"][pos]:
                # only valid moves are accepted (spec §2.1)
                return ToolResult(
                    ok=False,
                    observation=f"invalid move: room_{target} is not adjacent to "
                                f"room_{pos}. Valid doors: {graph['adjacency'][pos]}",
                    env_version="v1", env_version_before=before,
                    error_class=ErrorClass.INVALID_ACTION)
            self._positions[(team_id, slot)] = target
            finished = target == graph["exit"]
            if finished:
                self._solved[team_id] = True
            # native terminal also seals a submission (spec §6 / envs.base:
            # "a TaskAdapter's native terminal event also produces a
            # SealedSubmission"); first legal arrival freezes the result
            submission = None
            if finished:
                payload = {"start": graph["start"], "exit": graph["exit"],
                           "reached": target, "actor_slot": slot, "success": True}
                submission = SealedSubmission(
                    submission_id=f"{team_id}-exit",
                    team_id=team_id, actor_slot=slot, kind="native_terminal",
                    payload_ref="sha256:" + hashlib.sha256(json.dumps(
                        payload, sort_keys=True).encode()).hexdigest()[:16],
                    env_version="v2", seq=0, content=payload)
            return ToolResult(
                ok=True,
                observation=self._render_look(team_id, slot),
                env_version="v2", env_version_before=before,
                read_refs=[f"state:room_{target}"],
                write_refs=[f"state:pos_a{slot}"],
                sealed_submission=submission,
                episode_finished=finished,
                progress_observation=None)

        return ToolResult(ok=False, observation=f"unknown tool {action.tool_name}",
                          error_class=ErrorClass.INVALID_ACTION)

    async def score(self, submission) -> ScoreResult:
        success = False
        if submission is not None and submission.kind == "native_terminal":
            success = bool(submission.content.get("success", False))
        elif submission is not None:
            success = any(v.get("success", False)
                          for v in (submission.content or {}).values()) \
                if isinstance(submission.content, dict) else False
        return ScoreResult(
            official_score=1.0 if success else 0.0,
            success=success,
            status="scored" if submission is not None else "no_submission",
            grader_version=self.evaluator_revision,
            error_class=ErrorClass.OK if submission is not None
            else ErrorClass.NO_SUBMISSION)

    async def close(self, env: EnvHandle) -> None:
        self._positions.pop((env.team_id, env.actor_slot), None)
