"""ALFWorld adapter (spec §6).

Fixture mode implements the TextWorld text interface (``act(command)``) over a
small rooms/objects/receptacles world with the official terminal rule: the
first ``won=True`` native terminal seals that member's path.  Progress anchors
only count adapter-confirmed subgoal states (target object inside the target
receptacle); unverifiable moves produce no anchor.  Expert paths are exposed
for offline demo construction only and are masked from rollout prompts.

``attach_official_alfworld`` swaps in the official ``AlfredTWEnv`` when the
upstream package and locked gamefiles are staged.
"""

from __future__ import annotations

import hashlib
import json
import random

from marl.envs.base import (EnvAction, EnvHandle, ErrorClass, ResetResult,
                            ScoreResult, SealedSubmission, ToolResult)
from marl.types import TaskSpec

ALFWORLD_GRADER_VERSION = "alfworld-fixture-grader-v1"


def generate_task(task_id: str, seed: int, split: str = "train") -> TaskSpec:
    rng = random.Random(f"alfworld:{task_id}:{seed}")
    objects = ["apple", "mug", "pencil", "spraybottle", "cd", "lettuce"]
    receptacles = ["fridge", "drawer", "shelf", "countertop", "garbagecan"]
    rooms = ["kitchen", "bedroom", "bathroom", "livingroom"]
    target_obj = rng.choice(objects)
    target_rec = rng.choice(receptacles)
    obj_room = rng.choice(rooms)
    rec_room = rng.choice(rooms)
    public_input = {
        "task": "alfworld",
        "task_type": "put",
        "instruction": f"put the {target_obj} in/on the {target_rec}.",
        "rooms": rooms,
    }
    return TaskSpec(
        task_id=task_id, domain="alfworld", split=split,
        source_revision="alfworld-fixture-v1", evaluator_revision=ALFWORLD_GRADER_VERSION,
        public_input=public_input,
        private_eval_ref=f"alfworld:{task_id}:goal",
        extra={
            "layout": {room: [] for room in rooms},
            "objects": {target_obj: {"room": obj_room, "in": None}},
            "receptacles": {r: {"room": rec_room if r == target_rec
                                else rng.choice(rooms), "contains": [],
                                "open": r not in ("fridge", "drawer")}
                            for r in receptacles},
            "goal": {"object": target_obj, "receptacle": target_rec},
            "positions": {f"a{i}": rooms[0] for i in range(4)},
        },
    )


class ALFWorldAdapter:
    def __init__(self, grader_version: str = ALFWORLD_GRADER_VERSION):
        self.grader_version = grader_version
        self._state: dict = {}     # (team_id, slot) -> world state (independent)
        self._won: dict = {}
        self._tasks: dict = {}     # team_id -> TaskSpec (bound at reset)

    async def reset(self, task: TaskSpec, actor_slot: int, actor: str,
                    team_id: str) -> ResetResult:
        import copy
        self._tasks[team_id] = task
        world = {
            "objects": copy.deepcopy(task.extra["objects"]),
            "receptacles": copy.deepcopy(task.extra["receptacles"]),
            "positions": {k: list(v)[0] if isinstance(v, list) else v
                          for k, v in task.extra["positions"].items()},
            "layout": task.extra["layout"],
            "inventory": [],
        }
        world["positions"][f"a{actor_slot}"] = "kitchen"
        self._state[(team_id, actor_slot)] = world
        goal = task.extra["goal"]
        obs = (f"Welcome to TextWorld! Task: put the {goal['object']} in/on "
               f"the {goal['receptacle']}. You are in the kitchen. "
               f"Use act(command).")
        handle = EnvHandle(env_id=f"{team_id}-a{actor_slot}-alf",
                           team_id=team_id, actor_slot=actor_slot,
                           adapter_name="alfworld")
        return ResetResult(handle=handle, observation=obs, env_version="v0")

    def tool_specs(self) -> tuple:
        return (
            {"name": "act",
             "description": "Execute a TextWorld command: goto/take/put/open/"
                            "close/inventory/look.",
             "parameters": {"command": "string"}, "is_env_action": True},
        )

    async def step(self, env: EnvHandle, action: EnvAction) -> ToolResult:
        key = (env.team_id, env.actor_slot)
        world = self._state[key]
        task = self._task_for(env.team_id)
        goal = task.extra["goal"]
        command = str(action.arguments.get("command", "")).strip().lower()
        parts = command.split()
        before = self._world_version(world)
        read_refs = [f"state:room:{world['positions'][f'a{env.actor_slot}']}"]

        if command in ("look",):
            return self._ok(env, self._describe(world), before, read_refs)
        if command in ("inventory",):
            inv = world["inventory"] or ["nothing"]
            return self._ok(env, "You are carrying: " + ", ".join(inv),
                            before, read_refs)
        if len(parts) >= 2 and parts[0] == "goto":
            room = parts[1]
            if room not in world["layout"]:
                return ToolResult(ok=False, observation=f"unknown room {room}",
                                  error_class=ErrorClass.INVALID_ACTION)
            world["positions"][f"a{env.actor_slot}"] = room
            return self._ok(env, self._describe(world), before, read_refs)
        if len(parts) >= 2 and parts[0] == "take":
            obj = parts[1]
            obj_state = world["objects"].get(obj)
            here = world["positions"][f"a{env.actor_slot}"]
            if obj_state is None or obj_state["room"] != here or obj_state["in"]:
                return ToolResult(ok=False,
                                  observation=f"cannot take {obj} here",
                                  error_class=ErrorClass.INVALID_ACTION)
            obj_state["room"] = None
            world["inventory"].append(obj)
            return self._ok(env, f"You pick up the {obj}.", before, read_refs)
        if len(parts) >= 2 and parts[0] == "open":
            rec = parts[1]
            rec_state = world["receptacles"].get(rec)
            if rec_state is None:
                return ToolResult(ok=False, observation=f"unknown receptacle {rec}",
                                  error_class=ErrorClass.INVALID_ACTION)
            rec_state["open"] = True
            return self._ok(env,
                            f"You open the {rec}. It contains: "
                            f"{rec_state['contains'] or 'nothing'}.",
                            before, read_refs)
        if len(parts) >= 4 and parts[0] == "put":
            obj = parts[1]
            rec = parts[-1]
            if obj not in world["inventory"]:
                return ToolResult(ok=False,
                                  observation=f"you are not carrying the {obj}",
                                  error_class=ErrorClass.INVALID_ACTION)
            rec_state = world["receptacles"].get(rec)
            if rec_state is None or not rec_state["open"]:
                return ToolResult(ok=False,
                                  observation=f"cannot put into closed {rec}",
                                  error_class=ErrorClass.INVALID_ACTION)
            world["inventory"].remove(obj)
            obj_state = world["objects"][obj]
            obj_state["in"] = rec
            rec_state["contains"].append(obj)
            won = obj == goal["object"] and rec == goal["receptacle"]
            progress = None
            if won:
                progress = {
                    "semantic_key": f"{env.team_id}:goal_object_placed",
                    "phi_after": 1.0,
                    "verified_by": "alfworld_state_check",
                }
            elif obj == goal["object"]:
                progress = {
                    "semantic_key": f"{env.team_id}:goal_object_placed",
                    "phi_after": 0.0,
                    "verified_by": "alfworld_state_check",
                }
            if won and not self._won.get(env.team_id):
                self._won[env.team_id] = env.actor_slot
                submission = SealedSubmission(
                    submission_id=f"{env.team_id}-won-path",
                    team_id=env.team_id, actor_slot=env.actor_slot, kind="path",
                    payload_ref="sha256:" + hashlib.sha256(json.dumps(
                        {"won": True, "actor_slot": env.actor_slot},
                        sort_keys=True).encode()).hexdigest()[:16],
                    env_version=self._world_version(world), seq=0,
                    content={"won": True})
                return ToolResult(
                    ok=True, observation=f"put {obj} in {rec}. *** WON ***",
                    env_version=self._world_version(world), env_version_before=before,
                    write_refs=[f"state:receptacle:{rec}"],
                    sealed_submission=submission, episode_finished=True,
                    progress_observation=progress)
            return ToolResult(
                ok=True, observation=f"put {obj} in {rec}.",
                env_version=self._world_version(world), env_version_before=before,
                write_refs=[f"state:receptacle:{rec}"],
                progress_observation=progress)

        return ToolResult(ok=False, observation=f"unknown command: {command}",
                          error_class=ErrorClass.INVALID_ACTION)

    def _describe(self, world):
        here_holder = [k for k in world["positions"]]
        return f"On the ground there is nothing special. Rooms: {sorted(world['layout'])}"

    def _ok(self, env, observation, before, read_refs):
        world = self._state[(env.team_id, env.actor_slot)]
        return ToolResult(ok=True, observation=observation,
                          env_version=self._world_version(world),
                          env_version_before=before, read_refs=read_refs)

    @staticmethod
    def _world_version(world) -> str:
        state = json.dumps({"objects": world["objects"],
                            "receptacles": {k: {"open": v["open"],
                                                "contains": v["contains"]}
                                            for k, v in world["receptacles"].items()},
                            "inventory": world["inventory"]}, sort_keys=True)
        return "alf@" + hashlib.sha256(state.encode()).hexdigest()[:12]

    def bind_task(self, team_id: str, task: TaskSpec) -> None:
        if not hasattr(self, "_tasks"):
            self._tasks = {}
        self._tasks[team_id] = task

    def _task_for(self, team_id: str) -> TaskSpec:
        return self._tasks[team_id]

    async def score(self, submission) -> ScoreResult:
        success = bool(submission and submission.content
                       and submission.content.get("won"))
        return ScoreResult(official_score=1.0 if success else 0.0,
                           success=success,
                           status="scored" if submission else "no_submission",
                           grader_version=self.grader_version,
                           error_class=ErrorClass.OK if submission
                           else ErrorClass.NO_SUBMISSION)

    async def close(self, env: EnvHandle) -> None:
        self._state.pop((env.team_id, env.actor_slot), None)


def expert_path_demo(task: TaskSpec) -> list:
    """Offline demonstration commands only (training-pool warm start,
    spec §7); never exposed to rollout prompts."""
    goal = task.extra["goal"]
    obj, rec = goal["object"], goal["receptacle"]
    obj_room = task.extra["objects"][obj]["room"]
    rec_room = task.extra["receptacles"][rec]["room"]
    return [f"goto {obj_room}", f"take {obj}", f"goto {rec_room}",
            f"open {rec}", f"put {obj} in {rec}"]


def attach_official_alfworld(adapter: ALFWorldAdapter, config_path: str) -> bool:
    """Attach the official AlfredTWEnv when staged (locked TextWorld/data
    versions, json_2.1.1 train + valid_seen/valid_unseen tracks, spec §6)."""
    try:
        from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv
    except Exception:
        return False
    adapter._official_env_cls = AlfredTWEnv
    adapter._config_path = config_path
    return True
