"""MarlGroupWorkflow: one workflow call collects one complete task group
(plan v2 §4.2).

- One ``arun_episode(engine, data)`` call corresponds to one task group: it
  collects exactly ``G`` complete teams through the existing
  ``GroupCollector`` (whole-group resample on infra failure, retry-indexed
  team ids, wasted-resource accounting), assigns advantages with the
  experiment's assigner (E0/E1/E2 team broadcast, E4 graph residual),
  journals episodes + the 题组清单, and exports one AReaL trajectory dict
  (``gconfig.n_samples=1``; the data loader delivers ``P`` task positions per
  step with ``dynamic_bs=false``).
- Re-sampling the same task stays inside the collector (retry indexes
  change, task position / quota / policy version do not).
- A hard, non-retryable error (collector exhausted its bounded retries)
  raises ``MarlGroupHardError`` so the driver treats it as an explicit
  task-group failure (never an implicit task swap); the recorded cursor is
  where recovery resumes.
- Per-call state: the adapter, collector and engine wrapper are built inside
  ``arun_episode``; environments close with the team (§4.1).
"""

from __future__ import annotations

from marl.backends.areal.batch import to_areal_group
from marl.backends.areal.engine import (ArealRolloutEngine,
                                        derive_team_base_seed,
                                        policy_version_label)
from marl.rollout.group_collector import GroupCollector
from marl.types import TaskSpec


class MarlGroupHardError(RuntimeError):
    """Bounded retries exhausted for one task group — explicit, resumable."""


def _task_spec_from_row(row: dict) -> TaskSpec:
    return TaskSpec(
        task_id=str(row["task_id"]),
        domain=str(row.get("domain", "webshop")),
        split=str(row.get("split", "train")),
        source_revision=str(row.get("source_revision", "")),
        evaluator_revision=str(row.get("evaluator_revision", "")),
        public_input=row.get("public_input"),
        private_eval_ref=row.get("private_eval_ref"),
        extra=dict(row.get("extra") or {}),
    )


def task_schedule_row(task: TaskSpec) -> dict:
    """Dataset-row projection of a TaskSpec (the reverse of
    ``_task_spec_from_row``); exported once per training seed so every arm
    starts on the same schedule (plan v2 §7.2)."""
    return {
        "task_id": task.task_id,
        "domain": task.domain,
        "split": task.split,
        "source_revision": task.source_revision,
        "evaluator_revision": task.evaluator_revision,
        "public_input": task.public_input,
        "private_eval_ref": task.private_eval_ref,
        "extra": dict(task.extra or {}),
    }


def _workflow_base() -> tuple:
    """Inherit the locked AReaL ``RolloutWorkflow`` when importable so
    instance-passing and isinstance checks hold; plain object otherwise."""
    try:
        from areal.api.workflow_api import RolloutWorkflow
        return (RolloutWorkflow,)
    except Exception:
        return (object,)


class MarlGroupWorkflow(*_workflow_base()):
    """One arun_episode call = one complete task group (§4.2)."""

    def __init__(self, cfg=None, tokenizer=None, journal_dir: str = "",
                 concurrency: int = 4, max_group_retries: int = 3,
                 seed: int = 17, marl_spec: dict | None = None):
        # RPC 模式（AReaL 官方路径）：workflow 以"字符串类路径 + workflow_kwargs"
        # 跨进程传给 rollout worker，worker 用 kwargs 重新实例化。cfg 是内存里的
        # marl ResolvedConfig，不跨 RPC——worker 侧用 marl_spec（纯 JSON 元组：
        # experiment/seed/yaml 的 marl 块）在本地重建同一份 cfg。
        if cfg is None:
            if not marl_spec:
                raise ValueError(
                    "MarlGroupWorkflow needs cfg or marl_spec "
                    "(RPC path re-instantiates the class from kwargs)")
            from marl.backends.areal.train import resolve_marl_config
            cfg = resolve_marl_config(
                {"marl": marl_spec["yaml_dict_marl"]},
                marl_spec["experiment"], int(marl_spec["seed"]))
        self.cfg = cfg             # marl ResolvedConfig
        if isinstance(tokenizer, str):   # RPC path: tokenizer_path, load here
            from areal.utils.hf_utils import load_hf_tokenizer
            tokenizer = load_hf_tokenizer(tokenizer)
        self.tokenizer = tokenizer
        # runtime（Renderer/TeamRunner）吃 marl 的 TokenizerProtocol
        # （name/revision/encode/decode）；AReaL 路径加载的是裸 HF tokenizer
        # （无 .name）——包一层；引擎路径（ModelRequest.tokenizer）仍传裸对象，
        # AReaL 的 RPC 序列化只认 HF 原生类。
        if getattr(tokenizer, "name", None) is None:
            from marl.runtime.renderer import HFTokenizer
            self.protocol_tokenizer = HFTokenizer.from_raw(tokenizer)
        else:
            self.protocol_tokenizer = tokenizer
        self.journal_dir = journal_dir
        self.concurrency = concurrency
        self.max_group_retries = max_group_retries
        self.seed = seed

        # local imports keep CPU imports light; these builders are pure dict
        # / fixture code from the existing CLI entry
        from marl.cli import _roles, build_adapter, build_run_config
        self._build_adapter = build_adapter
        self._build_run_config = build_run_config
        self._roles = _roles

        self.run_config = build_run_config(cfg)
        self.roles = _roles(cfg)
        self.lambda_graph = cfg.training.graph_coef
        self.advantage_mode = cfg.training.advantage

    # ------------------------------------------------------------------
    def _assigner(self):
        if self.advantage_mode == "collaboration_graph":
            from marl.credit.propagate import GraphCreditAssigner
            return GraphCreditAssigner(
                token_cost_coef=self.cfg.training.token_cost_coef,
                score_mode=self.cfg.benchmark.score_mode,
                lambda_graph=self.lambda_graph)
        from marl.training.advantages import TeamAdvantageAssigner
        return TeamAdvantageAssigner(self.cfg.training.token_cost_coef,
                                     self.cfg.benchmark.score_mode)

    def _journal(self):
        from marl.rollout.journal import EpisodeJournal
        return EpisodeJournal(self.journal_dir)

    # ------------------------------------------------------------------
    async def arun_episode(self, engine, data):
        task = _task_spec_from_row(data["marl_task"]
                                   if "marl_task" in data else data)
        task_slot = int(data.get("marl_task_slot", 0))
        weight_version = _engine_weight_version(engine)
        base_seed = derive_team_base_seed(self.seed, weight_version, task_slot)

        sampler = ArealRolloutEngine(engine, tokenizer=self.tokenizer,
                                     context_limit=self.cfg.runtime.context_limit)
        adapter = self._build_adapter(self.cfg)
        from marl.runtime.episode import TeamRunner
        runner = TeamRunner(adapter, sampler, self.protocol_tokenizer,
                            self.run_config)
        collector = GroupCollector(runner, {"run_id": f"{task.task_id}-g{task_slot}"},
                                   max_group_retries=self.max_group_retries,
                                   concurrency=self.concurrency)

        # unique per (task, arm, update, task_slot): the journal's group
        # manifest is consumed exactly once by the step's preprocessing, and
        # the same task recurs across updates / epochs
        group_id = (f"{task.task_id}-"
                    f"{self.cfg.run.get('experiment', 'e2')}-"
                    f"u{weight_version}-s{task_slot}")
        group, stats, wasted = await collector.collect_complete_group(
            task=task,
            group_id=group_id,
            policy_version=policy_version_label(engine),
            attempts=self.cfg.rollout.attempts_per_problem,
            team_size=self.cfg.runtime.team_size,
            budget=self.cfg.budget_spec(),
            terminal_mode=self.cfg.runtime.submission_mode,
            chunk_tokens=self.cfg.runtime.chunk_tokens,
            communication=self.cfg.runtime.communication,
            roles=self.roles,
            base_seed=base_seed,
        )
        if group is None or stats is None:
            raise MarlGroupHardError(
                f"task group {group_id} exhausted {self.max_group_retries + 1} "
                f"whole-group attempts after {wasted} wasted tries; "
                f"task_slot={task_slot} (cursor is resumable)")

        assigner = self._assigner()
        adv_map = assigner.assign(group)
        sampler_version = sampler.pinned_version or weight_version

        journal = self._journal()
        for ep in group.ordered_episodes:
            journal.write_episode(ep)

        traj, manifest = to_areal_group(
            group, adv_map, task_slot=task_slot,
            weight_version=int(sampler_version),
            lambda_graph=self.lambda_graph)
        manifest["rewards_stats"] = stats.as_dict()
        manifest["group_id"] = group_id
        journal.write_group_manifest(group_id, manifest)
        return traj


def _engine_weight_version(engine) -> int:
    try:
        return int(engine.get_version())
    except Exception:
        return 0
