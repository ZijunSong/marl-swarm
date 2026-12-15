"""CLI entry points (spec §9.3):

    python -m marl.cli config  --experiment e4 --benchmark webshop
    python -m marl.cli doctor  --config configs/presets/s3_aggregation_smoke.yaml
    python -m marl.cli smoke   --config configs/presets/s3_aggregation_smoke.yaml
    python -m marl.cli smoke   --config configs/presets/s3_exploration_smoke.yaml
    python -m marl.cli prepare-data --benchmark webshop --seed 233
    python -m marl.cli audit-graph  --benchmark webshop \
        --output configs/graph/calibrated/webshop.yaml
    python -m marl.cli train   --config configs/experiments/e4.yaml
    python -m marl.cli eval    --run runs/webshop/e4/seed17/dev --split dev

``smoke`` completes: environment + collection + rescore + one update +
checkpoint round-trip, then writes a smoke report.  Smoke results are
fixture-level validations and never substitute formal results.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import deque

from marl.config import (REPO_ROOT, ResolvedConfig, dump_resolved, resolve_config)
from marl.rollout.engine import ScriptedEngine
from marl.rollout.group_collector import GroupCollector, TaskSampler
from marl.rollout.journal import EpisodeJournal, GroupLedger, atomic_write_json
from marl.runtime.episode import TeamRunner, assign_team_names
from marl.runtime.renderer import HashTokenizer
from marl.types import TeamSpec


# ---------------------------------------------------------------------------
# builders shared by commands
# ---------------------------------------------------------------------------


def build_adapter(cfg: ResolvedConfig):
    name = cfg.benchmark.name
    if name == "s3_aggregation":
        from marl.envs.aggregation import AggregationAdapter
        return AggregationAdapter()
    if name == "s3_exploration":
        from marl.envs.exploration import ExplorationAdapter
        return ExplorationAdapter()
    if name == "webshop":
        from marl.envs.webshop import WebShopAdapter, attach_official_env, \
            generate_catalog
        if not cfg.benchmark.fixture_mode:
            adapter = WebShopAdapter(catalog=[])
            webshop_root = cfg.benchmark.assets.get("webshop_root", "")
            if not webshop_root or not attach_official_env(
                    adapter, webshop_root,
                    items_file=cfg.benchmark.assets.get("official_items_file"),
                    num_products=cfg.benchmark.assets.get("official_num_products")):
                raise RuntimeError(
                    "webshop official env unavailable (fixture_mode=false "
                    f"but WebAgentTextEnv import failed at {webshop_root!r}; "
                    "staging deps missing)")
            return adapter
        catalog = generate_catalog(
            cfg.benchmark.assets.get("catalog_size", 200), cfg.runtime.seed)
        return WebShopAdapter(catalog=catalog)
    if name == "livecodebench":
        from marl.envs.code_execution import LiveCodeBenchAdapter, SandboxedPythonRunner
        return LiveCodeBenchAdapter(runner=SandboxedPythonRunner(timeout_s=8))
    if name == "alfworld":
        from marl.envs.alfworld import ALFWorldAdapter
        return ALFWorldAdapter()
    if name == "swebench":
        from marl.envs.code_execution import SandboxedPythonRunner
        from marl.envs.swe import SWEAdapter
        return SWEAdapter(runner=SandboxedPythonRunner(timeout_s=8))
    raise ValueError(f"unknown benchmark: {name}")


def fixture_tasks(cfg: ResolvedConfig, n_tasks: int) -> list:
    """Build fixture tasks for smoke / train when no official assets are staged."""
    name = cfg.benchmark.name
    if name == "s3_aggregation":
        from marl.envs.aggregation import generate_task
        return [generate_task(f"agg-fixture-{i:03d}", cfg.runtime.seed + i)
                for i in range(n_tasks)]
    if name == "s3_exploration":
        from marl.envs.exploration import generate_task
        depth = cfg.benchmark.assets.get("depth", 3)
        return [generate_task(f"exp-fixture-{i:03d}", cfg.runtime.seed + i,
                              depth=depth) for i in range(n_tasks)]
    if name == "webshop":
        from marl.envs.webshop import generate_catalog, generate_goal
        from marl.types import TaskSpec
        catalog = generate_catalog(cfg.benchmark.assets.get("catalog_size", 200),
                                   cfg.runtime.seed)
        tasks = []
        for i in range(n_tasks):
            goal = generate_goal(f"ws-fixture-{i:03d}", cfg.runtime.seed + i, catalog)
            tasks.append(TaskSpec(
                task_id=f"ws-fixture-{i:03d}", domain="webshop", split="train",
                source_revision="webshop-fixture-v1",
                evaluator_revision="webshop-fixture-grader-v1",
                public_input={"instruction": goal["instruction"]},
                private_eval_ref=f"webshop:goal:{goal['goal_id']}",
                extra={"goal": goal}))
        return tasks
    if name == "livecodebench":
        from marl.data.prepare import fixture_code_problems
        from marl.types import TaskSpec
        problems = fixture_code_problems(n_tasks, cfg.runtime.seed)
        return [TaskSpec(
            task_id=p["task_id"], domain="livecodebench", split="train",
            source_revision="fixture-code-v1",
            evaluator_revision="lcb-fixture-grader-v1",
            public_input={"statement": p["statement"]},
            private_eval_ref=f"problem:{p['task_id']}",
            extra={"public_tests": p["public_tests"],
                   "private_tests": p["private_tests"],
                   "question_id": p["task_id"],
                   # trainer-side fixture payload: the scripted policy needs it
                   "reference_solution": p["reference_solution"]})
            for p in problems]
    raise ValueError(f"no fixture task builder for benchmark: {name}")


def official_webshop_tasks(cfg: ResolvedConfig, n_tasks: int) -> list:
    """Official WebShop training tasks from the frozen goals asset
    (Phase 2 staging; doc s3_phase2_webshop_staging_20261214.md WS-A.2).

    Splits follow benchmark yaml §6.1: test [0,500) / dev [500,1500) /
    train [train_split_start, ...).  The frozen asset is integrity-gated:
    goals file sha256 must match frozen_manifest.json before any task is
    built (fail-closed, no silent asset drift)."""
    import hashlib
    import os as _os

    from marl.types import TaskSpec

    root = cfg.benchmark.assets.get("webshop_root", "")
    goals_rel = cfg.benchmark.assets.get("frozen_goals_file",
                                         "frozen_goals.json")
    goals_path = _os.path.join(root, goals_rel)
    manifest_path = _os.path.join(root, "frozen_manifest.json")
    if not _os.path.isfile(goals_path) or not _os.path.isfile(manifest_path):
        raise RuntimeError(f"official webshop assets missing: {goals_path}")
    manifest = json.load(open(manifest_path))
    if manifest.get("schema_version") != "rsi_webshop_frozen_v1":
        raise ValueError("unknown frozen manifest schema: "
                         f"{manifest.get('schema_version')!r}")
    h = hashlib.sha256(open(goals_path, "rb").read()).hexdigest()
    if h != manifest.get("goals_sha256"):
        raise RuntimeError("frozen goals sha256 drift: "
                           f"{h[:16]} != {str(manifest.get('goals_sha256'))[:16]}")
    goals_doc = json.load(open(goals_path))
    if goals_doc.get("schema_version") != "rsi_webshop_goals_v1":
        raise ValueError("unknown frozen goals schema")
    start = int(cfg.benchmark.assets.get("train_split_start", 1500))
    goals = goals_doc["goals"][start:start + int(n_tasks)]
    if len(goals) < int(n_tasks):
        raise RuntimeError(f"frozen goals exhausted at split start {start}: "
                           f"need {n_tasks}, have {len(goals)}")
    rev = f"rsi_webshop_frozen_v1@{manifest['goals_sha256'][:16]}"
    tasks = []
    for i, og in enumerate(goals):
        goal = {
            "goal_id": f"official-{start + i:05d}-{og['asin']}",
            "instruction": og["instruction_text"],
            "official_goal_index": start + i,
            "asin": og["asin"],
        }
        tasks.append(TaskSpec(
            task_id=goal["goal_id"], domain="webshop", split="train",
            source_revision=rev,
            evaluator_revision="webshop_official_reward_v1",
            public_input={"instruction": goal["instruction"]},
            private_eval_ref=f"webshop:official_goal:{start + i}",
            extra={"goal": goal,
                   "official_goal_index": start + i}))
    return tasks


def _call(name: str, **arguments) -> str:
    """One structured tool call text (json.dumps avoids f-string brace bugs)."""
    return "<tool_call>" + json.dumps(
        {"name": name, "arguments": arguments}, ensure_ascii=False) + "</tool_call>"


def build_scripted_engine(cfg: ResolvedConfig, tasks, tokenizer,
                          team_size: int) -> "SlotKeyedScriptedEngine":
    """Deterministic scripted policy per benchmark (fixture validation only —
    never a training signal source).  Scripts key on ``actor_slot`` because
    public names are drawn per team."""
    name = cfg.benchmark.name
    scripts: dict = {}
    chunk = cfg.runtime.chunk_tokens
    split = max(1, chunk // 2)

    if name == "s3_aggregation":
        task = tasks[0]
        values = task.extra["values"]
        per = [[] for _ in range(team_size)]
        for i, v in enumerate(values):
            per[i % team_size].append(v)
        answer = "#### " + json.dumps(sorted(values))
        for slot in range(team_size):
            scripts[f"slot{slot}"] = [
                {"text": _call("message", to=None,
                               text=f"my numbers: {per[slot]}"),
                 "split_at": split},
                {"text": _call("read_messages")},
                answer,
            ]
        return SlotKeyedScriptedEngine(tokenizer, scripts)

    if name == "s3_exploration":
        from marl.envs.exploration import ExplorationAdapter
        path = ExplorationAdapter().expert_path(tasks[0])
        moves = [{"text": _call("move", room=room), "split_at": split}
                 for room in path[1:]]
        for slot in range(team_size):
            scripts[f"slot{slot}"] = list(moves)
        return SlotKeyedScriptedEngine(tokenizer, scripts)

    if name == "webshop":
        goal = tasks[0].extra["goal"]
        option_calls = [_call("click", button=f"{k} {v}")
                        for k, v in goal["target_options"].items()]
        for slot in range(team_size):
            scripts[f"slot{slot}"] = [
                {"text": _call("search",
                               query=goal["target_options"].get("color", "")),
                 "split_at": split},
                {"text": _call("click", button="item[0]")},
                *[{"text": c} for c in option_calls],
                {"text": _call("click", button="Buy Now")},
            ]
        return SlotKeyedScriptedEngine(tokenizer, scripts)

    if name == "livecodebench":
        code = tasks[0].extra["reference_solution"]
        for slot in range(team_size):
            scripts[f"slot{slot}"] = [
                {"text": _call("write_program", code=code), "split_at": split},
                {"text": _call("run_public_tests")},
                {"text": _call("submit")},
            ]
        return SlotKeyedScriptedEngine(tokenizer, scripts)

    raise ValueError(f"no scripted policy for benchmark: {name}")


class SlotKeyedScriptedEngine(ScriptedEngine):
    """Scripted engine keyed on actor slots.  Runtime derives public names per
    team, so fixture scripts key on ``actor_slot``; per-(team, slot) cursor
    state is registered lazily and persists across a team's decisions."""

    def __init__(self, tokenizer, scripts_by_slot: dict,
                 policy_version: str = "scripted-v0"):
        self.scripts_by_slot = scripts_by_slot
        super().__init__(tokenizer, scripts={}, policy_version=policy_version)

    def _actor_key(self, request) -> str:
        # decision_id = "{team_id}-a{slot}-d{n}" -> stable per team attempt
        return request.decision_id.rsplit("-d", 1)[0]

    async def generate(self, request):
        key = self._actor_key(request)
        if key not in self.scripts:
            self.scripts[key] = list(
                self.scripts_by_slot.get(f"slot{request.actor_slot}", []))
            self._pending[key] = deque()
            self._cursor[key] = 0
        return await super().generate(request)


def build_run_config(cfg: ResolvedConfig) -> dict:
    from marl.config import load_role_profile
    return {
        "role_prompts": load_role_profile(cfg.runtime.role_profile),
        "action_protocol": ("native:s3_aggregation"
                            if cfg.benchmark.name == "s3_aggregation"
                            else "structured_tools"),
        "context_limit": cfg.runtime.context_limit,
        "run_id": cfg.run.get("run_id", "run"),
    }


def _roles(cfg: ResolvedConfig):
    if (cfg.runtime.team_size == 3
            and cfg.runtime.role_profile != "homogeneous"):
        return ["planner", "executor", "verifier"]
    return None


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------


def _build_team_spec(cfg: ResolvedConfig, task, team_id: str, group_id: str,
                     attempt: int, seed: int) -> TeamSpec:
    names = assign_team_names(seed, cfg.runtime.team_size, _roles(cfg))
    return TeamSpec(
        run_id="cli", group_id=group_id, attempt_index=attempt,
        team_id=team_id, policy_version="scripted-v0", seed=seed,
        actor_specs=[{"actor_slot": i, "public_name": n["public_name"],
                      "role": n["role"]} for i, n in enumerate(names)],
        budget=cfg.budget_spec(), task=task,
        communication=cfg.runtime.communication,
        terminal_mode=cfg.runtime.submission_mode,
        chunk_tokens=cfg.runtime.chunk_tokens)


def cmd_doctor(cfg: ResolvedConfig, args) -> int:
    checks = []
    tok = HashTokenizer()
    checks.append({"name": "tokenizer", "ok": True, "detail": tok.name})
    try:
        adapter = build_adapter(cfg)
        specs = adapter.tool_specs()
        checks.append({"name": "adapter", "ok": len(specs) > 0,
                       "detail": f"{type(adapter).__name__}, {len(specs)} tools"})
    except Exception as exc:
        checks.append({"name": "adapter", "ok": False, "detail": str(exc)})
        print(json.dumps({"doctor": "FAIL", "checks": checks}, ensure_ascii=False,
                         indent=2))
        return 1
    tasks = fixture_tasks(cfg, 1)
    engine = build_scripted_engine(cfg, tasks, tok, cfg.runtime.team_size)
    runner = TeamRunner(adapter, engine, tok, build_run_config(cfg))
    spec = _build_team_spec(cfg, tasks[0], "doctor-team", "doctor-g0", 0,
                            cfg.runtime.seed)
    record = asyncio.run(runner.run(spec))
    checks.append({"name": "episode",
                   "ok": record.status.value == "completed",
                   "detail": f"status={record.status.value} score="
                             f"{record.score.official_score if record.score else None}"})
    all_ok = all(c["ok"] for c in checks)
    print(json.dumps({"doctor": "PASS" if all_ok else "FAIL", "checks": checks},
                     ensure_ascii=False, indent=2))
    return 0 if all_ok else 1


def cmd_smoke(cfg: ResolvedConfig, args) -> int:
    """Environment + collection + rescore + one update + checkpoint
    round-trip (spec §9.3), with the §2 fixture validations asserted."""
    report: dict = {"config": cfg.benchmark.name, "checks": {}}
    tok = HashTokenizer()
    tasks = fixture_tasks(cfg, 2)
    adapter = build_adapter(cfg)
    engine = build_scripted_engine(cfg, tasks, tok, cfg.runtime.team_size)
    runner = TeamRunner(adapter, engine, tok, build_run_config(cfg))

    collector = GroupCollector(runner, {"run_id": "smoke"}, concurrency=4)
    groups = asyncio.run(collector.collect_complete_groups(
        tasks=tasks, attempts=cfg.rollout.attempts_per_problem,
        version="scripted-v0", team_size=cfg.runtime.team_size,
        budget=cfg.budget_spec(), terminal_mode=cfg.runtime.submission_mode,
        chunk_tokens=cfg.runtime.chunk_tokens,
        communication=cfg.runtime.communication, roles=_roles(cfg),
        base_seed=cfg.runtime.seed,
        token_cost_coef=cfg.training.token_cost_coef))

    report["checks"]["groups_collected"] = len(groups) == len(tasks)
    if not groups:
        print(json.dumps({"smoke": "FAIL", "reason": "no valid groups"},
                         ensure_ascii=False))
        return 1

    group, stats = groups[0]
    record = group.ordered_episodes[0]
    report["checks"]["fixture_validations"] = _fixture_validations(
        cfg, group, record)

    # ---- advantages (experiment-arm aware) ----
    assigner = _assigner_for(cfg)
    advantage_map = assigner.assign_many([g for g, _ in groups])
    report["checks"]["advantage_map_built"] = len(advantage_map) > 0

    # ---- batch: exact token alignment ----
    from marl.training.batch import BatchBuilder
    builder = BatchBuilder(lambda_graph=cfg.training.graph_coef,
                           advantage_mode=cfg.training.advantage)
    batch = builder.from_groups(groups, advantage_map)
    report["checks"]["batch_spans"] = len(batch.spans)
    report["checks"]["batch_tokens"] = batch.total_trainable_tokens()

    # ---- rescore sanity: behavior logprobs aligned on every span ----
    report["checks"]["logprobs_aligned"] = all(
        len(s.behavior_logprobs) == len(s.sampled_token_ids)
        for s in batch.spans)

    # ---- one update ----
    from marl.training.trainer import ReferenceTrainer
    trainer = ReferenceTrainer(clip_epsilon=cfg.training.clip_epsilon,
                               objective=cfg.training.objective,
                               kl_coef=cfg.training.kl_coef)
    result = trainer.update(batch)
    report["checks"]["update_loss"] = round(result.loss, 6)

    # ---- checkpoint round-trip ----
    from marl.training.checkpoint import CheckpointStore
    run_dir = os.path.join(cfg.run.get("run_dir", "runs"), "smoke",
                           f"{cfg.benchmark.name}-{cfg.runtime.seed}")
    os.makedirs(run_dir, exist_ok=True)
    store = CheckpointStore(run_dir)
    ckpt = store.commit(result, sampler_state={"cursor": 0})
    loaded = store.load_latest()
    report["checks"]["checkpoint_roundtrip"] = bool(
        loaded is not None
        and loaded.get("update_index") == result.update_index)
    report["checkpoint_dir"] = ckpt

    # ---- rescore: scoring rows follow the len(x)+k-1 indexing rule ----
    from marl.training.loss import scoring_rows
    report["checks"]["row_alignment"] = all(
        scoring_rows(len(s.prefix_token_ids), len(s.sampled_token_ids)) ==
        [len(s.prefix_token_ids) + k - 1
         for k in range(len(s.sampled_token_ids))]
        for s in batch.spans[:5])

    report["group_stats"] = [{"group_id": g.group_id, **s.as_dict()}
                             for g, s in groups]
    passed = all(v is True for v in report["checks"].values()
                 if isinstance(v, bool))
    report["smoke"] = "PASS" if passed else "FAIL"
    out_path = os.path.join(run_dir, "smoke_report.json")
    atomic_write_json(out_path, report)
    print(json.dumps({"smoke": report["smoke"], "checks": report["checks"]},
                     ensure_ascii=False, indent=2, default=str))
    print(f"report: {out_path}")
    return 0 if passed else 1


def _fixture_validations(cfg, group, record) -> bool:
    """§2 validation rows: team isolation, count-only notifications, each tool
    request executed exactly once, every request answered, duplicate-preserving
    aggregation answers."""
    ok = True
    events = record.event_manifest
    # isolation: all events carry this team's id
    ok = ok and all(ev["team_id"] == record.spec.team_id for ev in events)
    # notifications carry counts only (no message bodies)
    for ev in events:
        if ev["kind"] == "notification":
            payload = ev.get("extra", {}).get("payload", {})
            ok = ok and isinstance(payload.get("unread"), int) \
                and "text" not in payload
    # each tool request event id committed exactly once
    seen: dict = {}
    for ev in events:
        if ev["kind"] == "tool_request":
            eid = ev.get("extra", {}).get("payload", {}).get("event_id")
            if eid:
                seen[eid] = seen.get(eid, 0) + 1
    ok = ok and all(v == 1 for v in seen.values())
    # every dispatched request got a result
    n_results = sum(1 for ev in events if ev["kind"] == "tool_result")
    ok = ok and n_results >= len(seen)
    # aggregation fixture: success and duplicates preserved in the key
    if cfg.benchmark.name == "s3_aggregation":
        expected = sorted(group.ordered_episodes[0].spec.task.extra["values"])
        ok = ok and bool(record.score and record.score.success
                         and record.score.detail.get("expected") == expected)
    return bool(ok)


def cmd_prepare_data(cfg: ResolvedConfig, args) -> int:
    from marl.data.prepare import prepare
    report = prepare(args.benchmark, args.seed)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_audit_graph(cfg: ResolvedConfig, args) -> int:
    """Freeze calibrated edge strengths for a benchmark (spec §8.5 step 5)."""
    from marl.credit.graph import build_episode_graph
    from marl.credit.propagate import GraphCreditAssigner
    from marl.credit.replay import (CounterfactualReplayer, InterventionSpec,
                                    PairResult, capture_snapshot,
                                    freeze_calibration)
    from marl.runtime.renderer import Renderer, render_tool_specs
    from marl.envs.base import RUNTIME_TOOL_SPECS

    tok = HashTokenizer()
    tasks = fixture_tasks(cfg, 2)
    adapter = build_adapter(cfg)
    engine = build_scripted_engine(cfg, tasks, tok, cfg.runtime.team_size)
    runner = TeamRunner(adapter, engine, tok, build_run_config(cfg))
    collector = GroupCollector(runner, {"run_id": "audit"}, concurrency=2)
    groups = asyncio.run(collector.collect_complete_groups(
        tasks=tasks, attempts=2, version="scripted-v0",
        team_size=cfg.runtime.team_size, budget=cfg.budget_spec(),
        terminal_mode=cfg.runtime.submission_mode,
        chunk_tokens=cfg.runtime.chunk_tokens,
        communication=cfg.runtime.communication, roles=_roles(cfg),
        base_seed=cfg.runtime.seed))
    if not groups:
        print(json.dumps({"audit-graph": "FAIL", "reason": "no valid groups"}))
        return 1

    assigner = GraphCreditAssigner(score_mode=cfg.benchmark.score_mode,
                                   lambda_graph=cfg.training.graph_coef)
    graph_reports = []
    for group, _stats in groups:
        for ep in group.ordered_episodes:
            graph_reports.append(build_episode_graph(ep).summary())
            assigner.assign_episode(ep, 1.0)

    # counterfactual pairs on the fixture pool (bounded; support thresholds
    # apply honestly — low-support types are reported, never padded)
    replayer = CounterfactualReplayer(
        adapter=adapter,
        adapter_factory=lambda: build_adapter(cfg),
        renderer_factory=lambda: Renderer(
            tokenizer=tok, system_prompt="", tool_spec_text=render_tool_specs(
                adapter.tool_specs(), extra_tools=RUNTIME_TOOL_SPECS),
            task_public_text="", protocol="structured_tools"))
    record = groups[0][0].ordered_episodes[0]
    pairs = []
    eligible = [d for d in record.decisions
                if d["kind"] not in ("wait", "interrupted_by_notification",
                                     "woken")]
    for i, dec in enumerate(eligible[:2]):
        snapshot = capture_snapshot(record, dec["decision_id"])
        intervention = InterventionSpec(
            edge_type="uses", ref=f"audit-{i}", mode="mask",
            target_actor=dec["actor_id"], sample_id=f"audit-{i}")
        pairs.append(asyncio.run(replayer.run_pair(snapshot, intervention)))
    pairs.append(PairResult(sample_id="control-0", edge_type="uses",
                            censored=True,
                            censor_reason="unconsumed_control"))
    doc = freeze_calibration(pairs, benchmark=cfg.benchmark.name,
                             output_path=args.output)
    print(json.dumps({"audit-graph": "DONE",
                      "graph_reports": graph_reports,
                      "n_pairs": len(pairs),
                      "low_support_edge_types": doc["low_support_edge_types"],
                      "output": args.output}, ensure_ascii=False, indent=2,
                     default=str))
    return 0


def _assigner_for(cfg: ResolvedConfig):
    if cfg.training.advantage == "collaboration_graph":
        from marl.credit.propagate import GraphCreditAssigner
        return GraphCreditAssigner(
            token_cost_coef=cfg.training.token_cost_coef,
            score_mode=cfg.benchmark.score_mode,
            lambda_graph=cfg.training.graph_coef)
    from marl.training.advantages import TeamAdvantageAssigner
    return TeamAdvantageAssigner(cfg.training.token_cost_coef,
                                 cfg.benchmark.score_mode)


def cmd_train(cfg: ResolvedConfig, args) -> int:
    """The §5.1 collection loop (scripted-engine path; the vLLM path wires the
    same loop with a real tokenizer and LoRAPpoTrainer)."""
    if cfg.rollout.engine != "scripted":
        print("train with engine=vllm requires the 8-GPU launcher "
              "(scripts/launch_8gpu.sh); this path runs scripted fixtures")
        return 2
    run_id = cfg.run.get("run_id", "run")
    run_dir = os.path.join(cfg.run.get("run_dir", "runs"), cfg.benchmark.name,
                           cfg.run.get("experiment", "e2"),
                           f"seed{cfg.runtime.seed}", run_id)
    os.makedirs(run_dir, exist_ok=True)
    dump_resolved(cfg, os.path.join(run_dir, "resolved_config.json"))
    journal = EpisodeJournal(run_dir)
    ledger = GroupLedger(run_dir)
    tok = HashTokenizer()
    tasks = fixture_tasks(cfg, max(8, cfg.rollout.problems_per_update * 2))
    adapter = build_adapter(cfg)
    engine = build_scripted_engine(cfg, tasks, tok, cfg.runtime.team_size)
    runner = TeamRunner(adapter, engine, tok, build_run_config(cfg))
    collector = GroupCollector(runner, {"run_id": run_id}, concurrency=4)
    sampler = TaskSampler(tasks, seed=cfg.runtime.seed)
    assigner = _assigner_for(cfg)
    from marl.training.batch import BatchBuilder
    from marl.training.checkpoint import CheckpointStore, PolicyStore
    from marl.training.trainer import ReferenceTrainer
    builder = BatchBuilder(lambda_graph=cfg.training.graph_coef,
                           advantage_mode=cfg.training.advantage)
    store = CheckpointStore(run_dir)
    policy_store = PolicyStore(run_dir)
    trainer = ReferenceTrainer(clip_epsilon=cfg.training.clip_epsilon,
                               objective=cfg.training.objective,
                               kl_coef=cfg.training.kl_coef)

    version = policy_store.current_version()
    history = []
    for update_idx in range(cfg.training.updates):
        batch_tasks = sampler.next_tasks(cfg.rollout.problems_per_update)
        groups = asyncio.run(collector.collect_complete_groups(
            tasks=batch_tasks, attempts=cfg.rollout.attempts_per_problem,
            version=version, team_size=cfg.runtime.team_size,
            budget=cfg.budget_spec(),
            terminal_mode=cfg.runtime.submission_mode,
            chunk_tokens=cfg.runtime.chunk_tokens,
            communication=cfg.runtime.communication, roles=_roles(cfg),
            base_seed=cfg.runtime.seed + update_idx,
            token_cost_coef=cfg.training.token_cost_coef))
        if not groups:
            print(f"[train] update {update_idx}: no valid groups")
            continue
        advantage_map = assigner.assign_many(groups)
        batch = builder.from_groups(groups, advantage_map)
        batch.metadata["group_ids"] = [g.group_id for g, _ in groups]
        result = trainer.update(batch)
        store.commit(result, sampler_state=sampler.state())
        policy_store.publish(result.adapter_revision)
        version = policy_store.current_version()
        for g, _s in groups:
            ledger.confirm_group(g.group_id, update_idx)
            for ep in g.ordered_episodes:
                journal.write_episode(ep)
        history.append({"update": update_idx, "loss": result.loss,
                        "metrics": {k: v for k, v in result.metrics.items()
                                    if isinstance(v, (int, float))},
                        "zero_variance_groups": sum(
                            1 for _g, s in groups if s.zero_variance)})
        print(f"[train] update {update_idx}: loss={result.loss:.6f} "
              f"spans={len(batch.spans)} "
              f"tokens={batch.total_trainable_tokens()}")
    atomic_write_json(os.path.join(run_dir, "train_history.json"), history)
    print(f"[train] done: {len(history)} updates -> {run_dir}")
    return 0


def cmd_eval(cfg: ResolvedConfig, args) -> int:
    from marl.eval.evaluator import Evaluator
    if cfg.rollout.engine != "scripted":
        print("eval with engine=vllm requires the 8-GPU launcher; this path "
              "runs scripted fixtures")
        return 2
    manifest = args.manifest or os.path.join(
        REPO_ROOT, "data", "manifests", cfg.benchmark.name,
        f"{args.split}.jsonl")
    if not os.path.exists(manifest):
        print(f"[eval] manifest not found: {manifest}; run prepare-data first")
        return 2
    tok = HashTokenizer()
    adapter = build_adapter(cfg)

    def runner_factory(task):
        engine = build_scripted_engine(cfg, [task], tok, cfg.runtime.team_size)
        return TeamRunner(adapter, engine, tok, build_run_config(cfg))

    evaluator = Evaluator(runner_factory, concurrency=4)
    report = asyncio.run(evaluator.run(
        manifest_path=manifest, policy_version="scripted-v0", run_id=args.run,
        team_size=cfg.runtime.team_size, budget=cfg.budget_spec(),
        terminal_mode=cfg.runtime.submission_mode,
        chunk_tokens=cfg.runtime.chunk_tokens,
        communication=cfg.runtime.communication, roles=_roles(cfg),
        out_dir=os.path.join(args.run, "eval"), limit=args.limit,
        base_seed=cfg.runtime.seed))
    print(json.dumps({k: report[k] for k in
                      ("n_assigned", "n_scored", "n_unresolved",
                       "mean_official_score", "success_rate")},
                     ensure_ascii=False, indent=2))
    return 0


# ---------------------------------------------------------------------------
# entry
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="marl",
                                     description="marl-swarm runtime CLI")
    parser.add_argument("--config", default=None,
                        help="preset / experiment yaml (merged over defaults)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor")
    sub.add_parser("smoke")

    p = sub.add_parser("prepare-data")
    p.add_argument("--benchmark", required=True)
    p.add_argument("--seed", type=int, default=233)

    p = sub.add_parser("audit-graph")
    p.add_argument("--benchmark", required=True)
    p.add_argument("--split", default="calibration")
    p.add_argument("--checkpoint", default="checkpoints/init")
    p.add_argument("--output", default=None)

    sub.add_parser("train")

    p = sub.add_parser("eval")
    p.add_argument("--run", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--manifest", default=None)
    p.add_argument("--limit", type=int, default=None)

    p = sub.add_parser("config")
    p.add_argument("--experiment", default=None)
    p.add_argument("--benchmark", default=None)

    args = parser.parse_args(argv)

    if args.command == "config":
        cfg = resolve_config(experiment=args.experiment, benchmark=args.benchmark)
        print(json.dumps(cfg.archive(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "prepare-data":
        cfg = resolve_config()
        return cmd_prepare_data(cfg, args)

    overrides = {}
    if args.config:
        import yaml
        path = args.config if os.path.isabs(args.config) else \
            os.path.join(REPO_ROOT, args.config)
        with open(path, "r", encoding="utf-8") as f:
            overrides = yaml.safe_load(f) or {}
    cfg = resolve_config(overrides=overrides)
    cfg.run["run_id"] = getattr(args, "run", None) or cfg.run.get("run_id", "run")

    if args.command == "audit-graph":
        if args.output is None:
            args.output = os.path.join(REPO_ROOT, "configs", "graph",
                                       "calibrated", f"{args.benchmark}.yaml")
        cfg.benchmark.name = args.benchmark
        return cmd_audit_graph(cfg, args)
    if args.command == "doctor":
        return cmd_doctor(cfg, args)
    if args.command == "smoke":
        return cmd_smoke(cfg, args)
    if args.command == "train":
        return cmd_train(cfg, args)
    if args.command == "eval":
        return cmd_eval(cfg, args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
