"""s³ private number aggregation task (spec §2.1).

- Four English number words, values 1–99; duplicates are preserved when
  sorting.  The full multiset is partitioned across members as *private*
  observations; no member can succeed without communication.
- Interaction: members submit with the native ``#### [ints]`` protocol.
  Personal submissions are retained after a personal episode ends; at the work
  phase end, non-submitters are asked exactly once more (``s3_max_final``).
- Reward: success iff at least one legal final answer matches the complete
  list (as a sorted multiset).
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass

from marl.envs.base import (EnvAction, EnvHandle, ErrorClass, ResetResult,
                            ScoreResult, SealedSubmission, ToolResult)
from marl.types import TaskSpec

NUMBER_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
    8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen",
    14: "fourteen", 15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen",
    19: "nineteen", 20: "twenty", 30: "thirty", 40: "forty", 50: "fifty",
    60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety",
}


def number_to_words(n: int) -> str:
    if n in NUMBER_WORDS:
        return NUMBER_WORDS[n]
    tens, ones = divmod(n, 10)
    return f"{NUMBER_WORDS[tens * 10]} {NUMBER_WORDS[ones]}"


def generate_task(task_id: str, seed: int, num_values: int = 4,
                  value_range: tuple = (1, 99), split: str = "train") -> TaskSpec:
    """Deterministic task from a fixed seed (spec §2.1 训练题型)."""
    rng = random.Random(f"aggregation:{task_id}:{seed}")
    values = [rng.randint(*value_range) for _ in range(num_values)]
    public_input = {
        "task": "aggregation",
        "num_values": num_values,
        "value_range": list(value_range),
        "instruction": ("Each team member privately holds some English number "
                        "words. Communicate to aggregate ALL private values and "
                        "submit the full list sorted ascending as a JSON array "
                        "of integers after '####'. Duplicates must be kept."),
    }
    return TaskSpec(
        task_id=task_id,
        domain="s3_aggregation",
        split=split,
        source_revision="s3-aggregation-fixture-v1",
        evaluator_revision="s3-aggregation-grader-v1",
        public_input=public_input,
        private_eval_ref=f"aggregation:{task_id}:values",
        extra={"values": values},
    )


def partition_values(values: list, team_size: int) -> list:
    """Split the multiset across members; members with no value get none."""
    shards: list = [[] for _ in range(team_size)]
    for i, v in enumerate(values):
        shards[i % team_size].append(v)
    return shards


@dataclass
class AggregationAdapter:
    """Holds per-team task values; one adapter instance serves one group.

    The runtime annotates ``task.extra["team_size"]`` before reset so the
    private partition matches the configured team size.
    """

    evaluator_revision: str = "s3-aggregation-grader-v1"

    def __post_init__(self):
        self._values: dict = {}       # team_id -> full list

    # -- lifecycle -----------------------------------------------------------
    async def reset(self, task: TaskSpec, actor_slot: int, actor: str,
                    team_id: str) -> ResetResult:
        values = task.extra.get("values")
        if values is None:
            raise ValueError(f"task {task.task_id} has no values in extra")
        self._values.setdefault(team_id, list(values))
        team_size = int(task.extra.get("team_size", len(values)))
        shards = partition_values(values, team_size)
        mine = shards[actor_slot] if actor_slot < len(shards) else []
        words = ", ".join(number_to_words(v) for v in mine) if mine \
            else "(you hold no values)"
        observation = (f"Your private numbers are: {words}. Share them with "
                       f"teammates and aggregate all values.")
        handle = EnvHandle(env_id=f"{team_id}-a{actor_slot}-agg",
                           team_id=team_id, actor_slot=actor_slot,
                           adapter_name="aggregation")
        return ResetResult(handle=handle, observation=observation, env_version="v0")

    def tool_specs(self) -> tuple:
        # native s3 protocol: the final answer is submitted via '####'
        return (
            {"name": "submit_final_answer",
             "description": "Submit your final aggregated answer (native #### protocol).",
             "parameters": {}, "is_env_action": False},
        )

    async def step(self, env: EnvHandle, action: EnvAction) -> ToolResult:
        # aggregation has no interactive env ops; final answers arrive via the
        # native #### parse path in the runtime, never through step().
        return ToolResult(ok=False,
                          observation=f"unknown tool {action.tool_name}",
                          error_class=ErrorClass.INVALID_ACTION)

    async def score(self, submission) -> ScoreResult:
        if submission is None:
            return ScoreResult(official_score=0.0, success=False,
                               status="no_submission",
                               grader_version=self.evaluator_revision,
                               error_class=ErrorClass.NO_SUBMISSION)
        expected = sorted(self._values[submission.team_id])
        if submission.kind == "team_final_answers":
            candidates = []
            for entry in submission.content:
                parsed = _parse_answer(entry.get("answer"))
                if parsed is not None:
                    candidates.append(parsed)
        else:
            parsed = _parse_answer(submission.content)
            candidates = [parsed] if parsed is not None else []
        matched = any(c == expected for c in candidates)
        return ScoreResult(
            official_score=1.0 if matched else 0.0,
            success=matched,
            status="scored",
            grader_version=self.evaluator_revision,
            detail={"expected": expected,
                    "n_submissions": len(candidates)})

    async def close(self, env: EnvHandle) -> None:
        return None


def _parse_answer(payload) -> list | None:
    """Parse the payload sealed by the native #### protocol (JSON int array)."""
    if payload is None:
        return None
    if isinstance(payload, list):
        try:
            return [int(v) for v in payload]
        except Exception:
            return None
    text = str(payload)
    m = re.search(r"\[[^\[\]]*\]", text, re.DOTALL)
    if not m:
        return None
    try:
        return [int(v) for v in json.loads(m.group(0))]
    except Exception:
        return None


# Dev/test tasks keep 16 saved values and truncate to the first N so the same
# question can be reused for different team sizes (spec §2.1).
def make_split_tasks(seed: int, n_train: int, n_dev: int, n_test: int,
                     num_values: int = 4) -> dict:
    tasks = {"train": [], "dev": [], "test": []}
    for i in range(n_train):
        tasks["train"].append(generate_task(f"agg-train-{i:05d}", seed,
                                            num_values, split="train"))
    for i in range(n_dev):
        t = generate_task(f"agg-dev-{i:05d}", seed + 1, 16, split="dev")
        t.extra["full_values"] = t.extra["values"]
        tasks["dev"].append(t)
    for i in range(n_test):
        t = generate_task(f"agg-test-{i:05d}", seed + 2, 16, split="test")
        t.extra["full_values"] = t.extra["values"]
        tasks["test"].append(t)
    return tasks


def truncate_task(task: TaskSpec, n: int) -> TaskSpec:
    """Truncate a 16-value dev/test task to its first N values (team-size
    reuse, spec §2.1)."""
    values = task.extra.get("full_values", task.extra["values"])[:n]
    out = TaskSpec(**{k: v for k, v in task.__dict__.items() if k != "extra"})
    out.extra = {**task.extra, "values": values}
    return out
