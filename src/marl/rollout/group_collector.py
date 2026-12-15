"""Group collection (spec §2, §4.2, §5.1).

- All G attempts of a group run under one pinned policy version.
- The collector waits for the complete group before computing mean/std and
  enqueuing; an infra-failed group triggers a whole-group resample with wasted
  resources accounted separately.
- Valid groups with all-equal rewards (zero advantage) still count toward the
  collection budget.
- ``TaskSampler`` walks a fixed seeded schedule and exposes a cursor for
  checkpoint resume.
"""

from __future__ import annotations

import asyncio
import math
import uuid
from dataclasses import dataclass
from typing import Optional

from marl.runtime.episode import TeamRunner, assign_team_names
from marl.types import (BudgetSpec, CompleteGroup, EpisodeRecord, EpisodeStatus,
                        TaskSpec, TeamSpec, TerminalMode)


@dataclass
class GroupStats:
    rewards: list
    mean: float
    std: float                      # population std (ddof=0)
    zero_variance: bool

    def as_dict(self) -> dict:
        return {"rewards": self.rewards, "mean": self.mean, "std": self.std,
                "zero_variance": self.zero_variance}


def population_std(values: list) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    mean = sum(values) / n
    return math.sqrt(sum((v - mean) ** 2 for v in values) / n)


class TaskSampler:
    """Fixed-seed task schedule; the cursor is checkpointed (spec §4.2)."""

    def __init__(self, tasks: list, seed: int = 0):
        self.tasks = list(tasks)
        rng = __import__("random").Random(f"schedule:{seed}")
        self.schedule = list(range(len(self.tasks)))
        rng.shuffle(self.schedule)
        self.cursor = 0

    def next_tasks(self, n: int) -> list:
        out = []
        for _ in range(n):
            idx = self.schedule[self.cursor % len(self.schedule)]
            out.append(self.tasks[idx])
            self.cursor += 1
        return out

    def state(self) -> dict:
        return {"cursor": self.cursor}

    def load_state(self, state: dict) -> None:
        self.cursor = int(state.get("cursor", 0))


class GroupCollector:
    def __init__(self, runner: TeamRunner, run_config: dict,
                 max_group_retries: int = 3, concurrency: int = 4, log_fn=print):
        self.runner = runner
        self.run_config = run_config
        self.max_group_retries = max_group_retries
        self._sem = asyncio.Semaphore(concurrency)
        self.log = log_fn
        self.total_wasted_attempts = 0
        self.total_valid_groups = 0
        self.total_zero_variance_groups = 0

    # -------------------------------------------------------------- one group
    async def collect_complete_group(self, task: TaskSpec, group_id: str,
                                     policy_version: str, attempts: int,
                                     team_size: int, budget: BudgetSpec,
                                     terminal_mode: TerminalMode,
                                     chunk_tokens: int,
                                     communication: bool = True,
                                     roles: Optional[list] = None,
                                     base_seed: int = 17) -> tuple:
        """Returns ``(CompleteGroup | None, stats | None, wasted_attempts)``."""
        for retry in range(self.max_group_retries + 1):
            episodes = await asyncio.gather(*[
                self._run_attempt(task, group_id, attempt_index, retry,
                                  policy_version, team_size, budget, terminal_mode,
                                  chunk_tokens, communication, roles, base_seed)
                for attempt_index in range(attempts)
            ])
            wasted = sum(1 for ep in episodes
                         if ep.status == EpisodeStatus.INFRA_FAILED)
            self.total_wasted_attempts += wasted
            if wasted > 0:
                self.log(f"[collector] group {group_id} retry {retry}: "
                         f"{wasted} infra-failed attempt(s), resampling whole group")
                continue
            complete = CompleteGroup(
                task_id=task.task_id,
                group_id=group_id,
                policy_version=policy_version,
                expected_attempts=attempts,
                ordered_episodes=sorted(episodes,
                                        key=lambda ep: ep.spec.attempt_index),
            )
            stats = self.group_stats(complete)
            self.total_valid_groups += 1
            if stats.zero_variance:
                self.total_zero_variance_groups += 1
            return complete, stats, 0
        self.log(f"[collector] group {group_id} failed after "
                 f"{self.max_group_retries + 1} whole-group attempts")
        return None, None, self.max_group_retries * attempts

    async def _run_attempt(self, task, group_id, attempt_index, retry,
                           policy_version, team_size, budget, terminal_mode,
                           chunk_tokens, communication, roles, base_seed) -> EpisodeRecord:
        async with self._sem:
            team_id = f"{group_id}-a{attempt_index}-r{retry}"
            names = assign_team_names(
                seed=base_seed + attempt_index + 1000 * retry, team_size=team_size,
                roles=roles if communication else None)
            spec = TeamSpec(
                run_id=self.run_config.get("run_id", "run"),
                group_id=group_id,
                attempt_index=attempt_index,
                team_id=team_id,
                policy_version=policy_version,
                seed=base_seed + attempt_index + 1000 * retry,
                actor_specs=[
                    {"actor_slot": i, "public_name": entry["public_name"],
                     "role": entry["role"]}
                    for i, entry in enumerate(names)
                ],
                budget=budget,
                task=task,
                communication=communication,
                terminal_mode=terminal_mode,
                chunk_tokens=chunk_tokens,
            )
            return await self.runner.run(spec)

    # ------------------------------------------------------------------ stats
    @staticmethod
    def group_stats(group: CompleteGroup, token_cost_coef: float = 0.0) -> GroupStats:
        rewards = group.rewards(token_cost_coef)
        mean = sum(rewards) / len(rewards) if rewards else 0.0
        std = population_std(rewards)
        return GroupStats(rewards=rewards, mean=mean, std=std,
                          zero_variance=std <= 1e-12)

    # ------------------------------------------------------------------ batch
    async def collect_complete_groups(self, tasks: list, attempts: int,
                                      version: str, team_size: int,
                                      budget: BudgetSpec, terminal_mode: TerminalMode,
                                      chunk_tokens: int, communication: bool = True,
                                      roles: Optional[list] = None,
                                      base_seed: int = 17,
                                      token_cost_coef: float = 0.0) -> list:
        """Collect one complete group per task (spec §5.1 loop)."""
        groups = []
        for i, task in enumerate(tasks):
            group_id = f"{task.task_id}-{version}-g{i}"
            group, stats, wasted = await self.collect_complete_group(
                task=task, group_id=group_id, policy_version=version,
                attempts=attempts, team_size=team_size, budget=budget,
                terminal_mode=terminal_mode, chunk_tokens=chunk_tokens,
                communication=communication, roles=roles, base_seed=base_seed)
            if group is not None:
                groups.append((group, stats))
            else:
                self.log(f"[collector] skipping task {task.task_id}: no valid group")
        return groups
