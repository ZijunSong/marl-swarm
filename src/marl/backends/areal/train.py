"""AReaL training entry (plan v2 §5.2, §8).

    python -m marl.backends.areal.train \
        --config configs/areal/webshop_2gpu_smoke.yaml --experiment e2 --seed 17

The user-facing yaml holds BOTH layers: areal top-level keys (cluster /
actor / rollout / gconfig / ...) and a ``marl:`` block (P / G / budgets /
benchmark).  At startup this module

1. merges the §8.1 core block with the yaml, validates + prints the frozen
   settings (identical across E0/E1/E2/E4),
2. resolves the marl layer (three-layer merge, experiment yaml applied),
3. writes a sanitized areal-only copy (``marl`` key stripped — OmegaConf
   struct merge would reject unknown keys) into the run dir and hands it to
   ``load_expr_config``,
4. exports the seeded task schedule (§7.2) once per seed,
5. runs the locked ``PPOTrainer`` lifecycle with our dataset and the
   ``MarlGroupWorkflow`` instance.

Whole-step preprocessing (``marl_step_preprocess``: manifest audit, P×G
check, §5.1 team-equal scaling, empty-batch flag) runs between rollout
collection and ``actor.compute_advantages`` — via the reviewable upstream
patch (``patch/rl_trainer_marl_team_equal.patch`` against the locked SHA)
which calls ``marl_step_preprocess`` directly, or via the in-process
fallback wrapper (no empty-batch skip possible there; the patch is required
for correct empty-step handling).

``areal`` / torch are lazy imports: config building and validation run on
CPU without the framework.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# repo root: src/marl/backends/areal/train.py → up five levels
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

LOCKED_AREAL_VERSION = "v2.1.2"
LOCKED_AREAL_SHA = "f5706481368e1c61dc4dbbb04561c6a881cc793a"


# ---------------------------------------------------------------------------
# §8.1 config assembly
# ---------------------------------------------------------------------------

CORE_AREAL_CONFIG = {
    "dynamic_bs": False,
    "critic": None,
    "ref": None,
    "cluster": {"n_nodes": 1, "n_gpus_per_node": 2},
    "scheduler": {"type": "local"},
    "train_dataset": {"batch_size": 1, "shuffle": False},
    "gconfig": {
        "n_samples": 1,
        "temperature": 1.0,
        "top_p": 1.0,
        "frequency_penalty": 0.0,
        "reward_normalization": False,
    },
    "rollout": {
        "_version": "v1",
        "backend": "vllm:d1",
        "max_head_offpolicyness": 0,
        "use_lora": True,
    },
    "vllm": {"enable_lora": True, "max_lora_rank": 16},
    "actor": {
        "_version": "v1",
        "backend": "fsdp:d1",
        "dtype": "bfloat16",
        "disable_dropout": True,
        "gradient_checkpointing": True,
        "use_lora": True,
        "weight_update_mode": "disk",
        "lora_rank": 16,
        "lora_alpha": 32,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "optimizer": {"lr": 5.0e-6, "gradient_clipping": 1.0},
        "ppo_n_minibatches": 2,
        "loss_aggregation": "token_mean",
        "eps_clip": 0.2,
        "eps_clip_higher": None,
        "c_clip": None,
        "kl_ctl": 0.0,
        "importance_sampling_level": "token",
        "use_decoupled_loss": False,
        "recompute_logprob": True,   # r16 contract: pairs with prox_logp forward
        "reward_bias": 0.0,
        "reward_scaling": 1.0,
        "reward_norm": None,
        "adv_norm": None,
        "rejection_sampling": None,
        "mask_no_eos_with_zero": False,
        "advantage": {
            "compute": {
                "implementation":
                    "marl.backends.areal.advantage.precomputed_team_advantage",
            },
        },
    },
    "recover": {"mode": "on", "freq_steps": 1},
}

#: fields that must never drift across the four arms (§5.2 check 4: printed
#: and asserted at startup; identical config for E0/E1/E2/E4)
FROZEN_ACTOR_FIELDS = {
    "loss_aggregation": "token_mean",
    "eps_clip": 0.2,
    "kl_ctl": 0.0,
    "importance_sampling_level": "token",
    "use_decoupled_loss": False,
    # r16: must be True — with False the trainer skips compute_logp and the
    # actor sees prox_logp=None under the default prox_logp_method='recompute'
    "recompute_logprob": True,
}
FROZEN_ACTOR_NONE_FIELDS = ("eps_clip_higher", "c_clip", "reward_norm",
                            "adv_norm", "rejection_sampling")
FROZEN_PRINT_KEYS = ("loss_aggregation", "eps_clip", "kl_ctl",
                     "importance_sampling_level", "use_decoupled_loss",
                     "recompute_logprob", "eps_clip_higher", "c_clip",
                     "reward_norm", "adv_norm", "rejection_sampling")


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def experiment_settings(experiment: str) -> dict:
    """The only fields an arm may change (plan v2 §2/§8.1; mirrors
    configs/experiments/*.yaml)."""
    if experiment == "e0":
        return {"team_size": 1, "communication": False,
                "advantage": "team"}
    if experiment == "e1":
        return {"team_size": 3, "communication": True, "advantage": "team"}
    if experiment == "e2":
        return {"team_size": 3, "communication": True, "advantage": "team"}
    # e2off = official-mode smoke (WS-D): identical semantics to e2, distinct
    # identity so trial/run_dir never collide with fixture smoke artifacts.
    if experiment == "e2off":
        return {"team_size": 3, "communication": True, "advantage": "team"}
    if experiment == "e4":
        return {"team_size": 3, "communication": True,
                "advantage": "collaboration_graph"}
    raise ValueError(f"unknown experiment arm: {experiment}")


def build_areal_config(areal_yaml: dict, experiment: str, seed: int) -> dict:
    """Merge §8.1 core block <- areal yaml <- experiment/seed overrides."""
    cfg = deep_merge(CORE_AREAL_CONFIG, areal_yaml)
    cfg.setdefault("experiment_name", "s3")
    # trial_name is FORCE-derived from the arm, never taken from the yaml:
    # a yaml-hardcoded trial_name leaks identity across arms (p3 root
    # cause — `--experiment e4` kept trial_name e2-seed17, so arm e4
    # recovered e2's finished checkpoint and exited 0-step rc=0).
    cfg["trial_name"] = f"{experiment}-seed{seed}"
    cfg["seed"] = int(seed)
    cfg["total_train_epochs"] = int(cfg.get("total_train_epochs", 1))
    return cfg


def _cfg_get(cfg, key, default=None):
    """Read a key from either a plain dict (merged yaml) or a resolved
    AReaL dataclass config (post load_expr_config)."""
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _nested_get(obj, *keys):
    for k in keys:
        obj = _cfg_get(obj, k, None)
        if obj is None:
            return None
    return obj


def validate_frozen_settings(cfg) -> list:
    """Assert the frozen settings (§5.2 check 4); returns problem lines.
    Accepts both the merged config dict and the resolved PPOConfig."""
    problems = []
    actor = _cfg_get(cfg, "actor", {}) or {}
    for key, expected in FROZEN_ACTOR_FIELDS.items():
        actual = _cfg_get(actor, key)
        if key == "kl_ctl" and actual is not None \
                and not isinstance(actual, (int, float)):
            # kl_ctl may arrive as float (right after load_expr_config; r7
            # runtime-verified) or as a KLControllerConfig dataclass (after
            # trainer-stage resolution); the frozen claim is horizon == 0.0
            actual = _cfg_get(actual, "horizon")
        if actual != expected:
            problems.append(f"actor.{key} = {actual!r}, expected "
                            f"{expected!r}")
    for key in FROZEN_ACTOR_NONE_FIELDS:
        actual = _cfg_get(actor, key)
        if actual is not None:
            problems.append(f"actor.{key} must be null, got "
                            f"{actual!r}")
    impl = _nested_get(actor, "advantage", "compute", "implementation")
    if impl != "marl.backends.areal.advantage.precomputed_team_advantage":
        problems.append("actor.advantage.compute.implementation is not the "
                        "marl precomputed-team hook")
    gconfig = _cfg_get(cfg, "gconfig", {}) or {}
    if _cfg_get(gconfig, "n_samples") != 1:
        problems.append("gconfig.n_samples must be 1 (one workflow call = "
                        "one task group collecting G teams internally)")
    if _cfg_get(gconfig, "temperature") != 1.0 \
            or _cfg_get(gconfig, "top_p") != 1.0:
        problems.append("gconfig sampling must be temperature=1, top_p=1")
    if _cfg_get(_cfg_get(cfg, "rollout", {}) or {},
                "max_head_offpolicyness") != 0:
        problems.append("rollout.max_head_offpolicyness must be 0 (§5.3 "
                        "synchronous collection)")
    if _cfg_get(cfg, "dynamic_bs") is not False:
        problems.append("dynamic_bs must be false")
    return problems


def run_dir_of(config) -> str:
    """Journal root, shared by the workflow and the upstream patch:
    fileroot/experiment_name/trial_name."""
    return os.path.join(str(config.cluster.fileroot),
                        str(config.experiment_name),
                        str(config.trial_name))


def marl_runtime_summary(cfg, experiment: str, seed: int) -> dict:
    """The marl-side values the workflow consumes (P, G, budgets, caps),
    read from the resolved ResolvedConfig — no duplicated defaults here."""
    settings = experiment_settings(experiment)
    return {
        "experiment": experiment,
        "seed": int(seed),
        "P": int(cfg.rollout.problems_per_update),
        "G": int(cfg.rollout.attempts_per_problem),
        "team_size": int(cfg.runtime.team_size),
        "communication": bool(cfg.runtime.communication),
        "advantage": str(cfg.training.advantage),
        "lambda_graph": float(cfg.training.graph_coef),
        "lambda_cost": float(cfg.training.token_cost_coef),
        "team_token_budget": int(cfg.runtime.team_token_budget),
        "chunk_tokens": int(cfg.runtime.chunk_tokens),
        "max_request_tokens": int(cfg.runtime.max_request_tokens),
        "context_limit": int(cfg.runtime.context_limit),
        "benchmark": str(cfg.benchmark.name),
        "score_mode": str(cfg.benchmark.score_mode),
        "expected_teams_per_step": int(cfg.rollout.problems_per_update
                                       * cfg.rollout.attempts_per_problem),
    }


# ---------------------------------------------------------------------------
# dataset: task-schedule rows over a fixed seeded schedule (§7.2)
# ---------------------------------------------------------------------------


class TaskScheduleDataset:
    """Map-style dataset yielding one task row per item in the frozen
    ``task_schedule.jsonl`` order.  Every arm starts on the same order."""

    def __init__(self, schedule: list):
        self.schedule = list(schedule)

    def __len__(self):
        return len(self.schedule)

    def __getitem__(self, idx: int) -> dict:
        row = self.schedule[idx % len(self.schedule)]
        if isinstance(row, str):
            row = json.loads(row)
        return {
            "marl_task_slot": idx % len(self.schedule),
            "marl_task": dict(row),
        }


def export_task_schedule(cfg, path: str) -> str:
    """Export the seeded schedule once per training seed (§7.2)."""
    import random

    from marl.backends.areal.workflow import task_schedule_row
    from marl.cli import fixture_tasks, official_webshop_tasks
    n = max(8, cfg.rollout.problems_per_update * 2)
    # Phase 2 staging: fixture_mode=false pulls official frozen goals
    # (integrity-gated), fixture mode keeps the deterministic fixtures.
    if cfg.benchmark.fixture_mode:
        tasks = fixture_tasks(cfg, n)
    else:
        tasks = official_webshop_tasks(cfg, n)
    rng = random.Random(f"schedule:{cfg.runtime.seed}")
    order = list(range(len(tasks)))
    rng.shuffle(order)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for i in order:
            f.write(json.dumps(task_schedule_row(tasks[i]),
                               ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return path


def load_task_schedule(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# whole-step preprocessing (patch entry point; §5.1/§5.2)
# ---------------------------------------------------------------------------


def load_step_manifests(rollout_batch: list, journal_dir: str) -> list:
    """Collect the step's group manifests from the journal by the batch's
    group ids (§5.2: 分发前用清单核对队伍分母).

    Group ids arrive as one entry per row (``to_areal_group`` repeats the
    group's id on every row), so they are de-duplicated before loading:
    loading per occurrence would multiply ``manifest_teams`` by the row
    count and trip the P×G denominator gate."""
    seen: set = set()
    manifests = []
    for traj in rollout_batch:
        ids = traj.get("marl_group_id") or []
        if isinstance(ids, str):
            ids = [ids]
        for gid in ids:
            if not gid or gid in seen:
                continue
            seen.add(gid)
            path = os.path.join(journal_dir, "groups", f"{gid}.json")
            if not os.path.exists(path):
                raise RuntimeError(
                    f"group manifest missing for {gid}: the workflow journal "
                    f"is part of the training contract")
            with open(path, "r", encoding="utf-8") as f:
                manifests.append(json.load(f))
    return manifests


def marl_step_preprocess(rollout_batch: list, config, global_step: int) -> bool:
    """Called by the patched ``rl_trainer`` before ``actor.compute_advantages``.

    Audits the whole-step batch against the group manifests, applies the §5.1
    team-equal scaling in place, and returns the empty-batch flag: when True
    the caller must skip ``ppo_update`` and ``step_lr_scheduler`` (the task
    schedule is still accounted; the normal version-sync flow publishes the
    same weights again).

    Re-entrant safe (r14): the batch is consumed in place (string identity
    fields dropped, scaled adv attached), so an already-preprocessed batch —
    detected as ``marl_scaled_adv`` present + ``marl_group_id`` gone —
    passes through untouched with the first call's verdict.
    """
    if rollout_batch and "marl_group_id" not in rollout_batch[0] \
            and "marl_scaled_adv" in rollout_batch[0]:
        return False
    # r13 lesson: the rollout batch reaches the controller with its tensors
    # wrapped as AReaL ``RTensor`` (engine results are remotized into HTTP
    # shards at the RPC boundary).  Official controller-side paths never
    # touch these tensors directly — they hand the batch to engine RPCs
    # whose server side localizes it.  Our preprocessing is the first
    # controller-side tensor consumer, so it materializes exactly the
    # fields it reads and re-exports its own output (scaled adv / dropped
    # strings); every other field keeps the official RTensor round-trip.
    fetched_sids = _localize_preprocess_fields(rollout_batch)
    try:
        from marl.backends.areal.batch import prepare_step_batch
        manifests = load_step_manifests(rollout_batch, run_dir_of(config))
        summary = marl_runtime_summary_cache(config)
        stats, is_empty = prepare_step_batch(
            rollout_batch, manifests,
            expected_teams=summary["expected_teams_per_step"])
    finally:
        _release_fetch_buffer(fetched_sids)
    print(f"[marl-areal] step {global_step}: {stats}", flush=True)
    if is_empty:
        print(f"[marl-areal] step {global_step}: empty batch (T_all=0) — "
              f"skipping ppo_update and LR scheduler", flush=True)
    return is_empty


#: fields the whole-step preprocessing reads from each traj; the rest of the
#: batch stays in the official RTensor shard-reference form
_MARL_PREPROCESS_KEYS = ("loss_mask", "marl_raw_adv", "marl_team_slot",
                         "marl_task_slot", "versions")


def _localize_preprocess_fields(rollout_batch: list) -> list:
    """Materialize the RTensor-wrapped fields the preprocessing reads, in
    place.  Returns the shard ids that were fetched (so the controller-side
    fetch buffer can be released after use).  Duck-typed: with real torch
    tensors (CPU tests, SPMD mode) this is a no-op."""
    fetched: list = []
    for traj in rollout_batch:
        for key in _MARL_PREPROCESS_KEYS:
            val = traj.get(key)
            # structural duck-type of AReaL RTensor (shard ref + to_local);
            # real torch.Tensor has neither
            if hasattr(val, "to_local") and hasattr(val, "shard"):
                fetched.append(val.shard.shard_id)
                traj[key] = val.to_local()
    return fetched


def _release_fetch_buffer(shard_ids: list) -> None:
    """Drop the controller-side RTensor fetch-buffer copies this hook
    created (each role keeps a process-local buffer; ours must not grow
    per training step)."""
    if not shard_ids:
        return
    try:
        from areal.infra.rpc.rtensor import clear_fetch_buffer
        clear_fetch_buffer(shard_ids)
    except Exception:
        pass          # areal absent (CPU tests) — nothing to release


def marl_runtime_summary_cache(config):
    """Resolve the marl layer from the areal config's seed/arm for the
    preprocessing hook (the marl yaml block is not carried by PPOConfig)."""
    if getattr(config, "_marl_summary_cache", None) is None:
        marl_yaml = dict(getattr(config, "marl", None) or {})
        seed = int(getattr(config, "seed", 17))
        experiment = str(getattr(config, "trial_name", "e2-seed17"))
        # trial_name is "<arm>-seed<seed>"; recover the arm name
        experiment = experiment.rsplit("-seed", 1)[0] if "-seed" in \
            experiment else "e2"
        cfg, _ = resolve_marl_config({"marl": marl_yaml}, experiment, seed)
        summary = marl_runtime_summary(cfg, experiment, seed)
        config._marl_summary_cache = summary
    return config._marl_summary_cache


# ---------------------------------------------------------------------------
# entry
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="s3 team-RL on AReaL (plan v2 §8.2)")
    p.add_argument("--config", required=True,
                   help="configs/areal/<name>.yaml (areal keys + marl block)")
    p.add_argument("--experiment", required=True,
                   choices=["e0", "e1", "e2", "e2off", "e4"])
    p.add_argument("--seed", type=int, default=17)
    return p.parse_args(argv)


def load_config_yaml(path: str) -> dict:
    import yaml
    if not os.path.isabs(path):
        path = os.path.join(REPO_ROOT, path)
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_marl_config(yaml_dict: dict, experiment: str, seed: int):
    """The marl layer (benchmark/runtime/rollout/training) the workflow
    consumes: three-layer merge with the existing configs/experiments arm
    yaml applied, the areal config's ``marl`` block on top as explicit
    overrides, and the training seed applied."""
    from marl.config import resolve_config
    marl_yaml = dict(yaml_dict.get("marl") or {})
    benchmark = marl_yaml.pop("benchmark", None)   # selects the benchmark layer
    # benchmark_overrides: dict merged into the benchmark layer (Phase 2
    # staging — e.g. {fixture_mode: false, assets: {...}} flips official
    # mode; unknown keys must live here, struct validation is downstream)
    bench_over = marl_yaml.pop("benchmark_overrides", None)
    if bench_over is not None:
        if not isinstance(bench_over, dict):
            raise ValueError("marl.benchmark_overrides must be a mapping")
        benchmark = benchmark or bench_over.get("name")
        bench_over = {k: v for k, v in bench_over.items() if k != "name"}
        marl_yaml["benchmark"] = bench_over
    marl_yaml.setdefault("runtime", {})
    marl_yaml["runtime"] = {**marl_yaml["runtime"], "seed": int(seed)}
    cfg = resolve_config(experiment=experiment, benchmark=benchmark,
                         overrides=marl_yaml)
    return cfg


def sanitize_areal_yaml(yaml_dict: dict) -> dict:
    """Drop marl-side keys so the yaml passes AReaL's strict OmegaConf
    struct merge (unknown top-level keys are rejected)."""
    return {k: v for k, v in yaml_dict.items() if k != "marl"}


def print_startup(settings: dict, areal_cfg: dict, problems: list) -> None:
    print("[marl-areal] frozen settings (identical across E0/E1/E2/E4):")
    for key in FROZEN_PRINT_KEYS:
        print(f"  actor.{key} = {areal_cfg.get('actor', {}).get(key)!r}")
    print("  actor.advantage.compute.implementation = "
          f"{areal_cfg.get('actor', {}).get('advantage', {}).get('compute', {}).get('implementation')!r}")
    print(f"  rollout.max_head_offpolicyness = "
          f"{areal_cfg.get('rollout', {}).get('max_head_offpolicyness')!r}")
    print(f"  dynamic_bs = {areal_cfg.get('dynamic_bs')!r}, "
          f"gconfig.n_samples = {areal_cfg.get('gconfig', {}).get('n_samples')!r}")
    print(f"[marl-areal] arm settings: {settings}")
    if problems:
        for p in problems:
            print(f"[marl-areal] FROZEN-SETTING VIOLATION: {p}",
                  file=sys.stderr)
        raise SystemExit(2)


def main(argv=None) -> int:
    args = parse_args(argv)
    yaml_dict = load_config_yaml(args.config)
    areal_cfg = build_areal_config(yaml_dict, args.experiment, args.seed)
    problems = validate_frozen_settings(areal_cfg)
    settings = experiment_settings(args.experiment)
    print_startup(settings, areal_cfg, problems)

    run_dir = os.path.join(
        str((areal_cfg.get("cluster") or {}).get("fileroot", "runs")),
        str(areal_cfg.get("experiment_name", "s3")),
        str(areal_cfg.get("trial_name", "trial")))
    os.makedirs(run_dir, exist_ok=True)

    cfg = resolve_marl_config(yaml_dict, args.experiment, args.seed)
    summary = marl_runtime_summary(cfg, args.experiment, args.seed)
    with open(os.path.join(run_dir, "resolved_config.json"), "w",
              encoding="utf-8") as f:
        json.dump({"areal": areal_cfg, "marl_summary": summary,
                   "marl_resolved": cfg.archive()},
                  f, ensure_ascii=False, indent=2, sort_keys=True)
    print(f"[marl-areal] resolved config -> {run_dir}/resolved_config.json")

    schedule_path = export_task_schedule(cfg, os.path.join(
        run_dir, "task_schedule.jsonl"))
    schedule = load_task_schedule(schedule_path)
    print(f"[marl-areal] task schedule ({len(schedule)} tasks) -> "
          f"{schedule_path}")

    # ---- heavy imports (GPU path only) -----------------------------------
    try:
        import areal  # noqa: F401
    except Exception as exc:      # pragma: no cover - CPU environments
        print(f"[marl-areal] areal not importable in this environment ({exc});"
              f" config/validate/schedule only")
        return 0
    print(f"[marl-areal] areal (locked {LOCKED_AREAL_VERSION}, "
          f"sha {LOCKED_AREAL_SHA[:12]}…)")

    import torch

    from areal import PPOTrainer
    from areal.api.cli_args import PPOConfig, load_expr_config

    # AReaL merges the yaml with CLI overrides; unknown top-level keys are
    # rejected by the struct merge, so hand it the sanitized copy.
    sanitized_path = os.path.join(run_dir, "resolved_areal.yaml")
    with open(sanitized_path, "w", encoding="utf-8") as f:
        import yaml as _yaml
        _yaml.safe_dump(sanitize_areal_yaml(yaml_dict), f,
                        allow_unicode=True, sort_keys=True)
    from marl.backends.areal.workflow import MarlGroupWorkflow  # noqa: F401 (import sanity)

    dataset = TaskScheduleDataset(schedule)

    # hydra overrides use key=value (no -- prefix; verified against the
    # locked version's docs and parse_cli_args)
    config, _ = load_expr_config(
        ["--config", sanitized_path,
         f"experiment_name={areal_cfg['experiment_name']}",
         f"trial_name={areal_cfg['trial_name']}",
         f"seed={args.seed}"],
        PPOConfig)
    config._marl_summary_cache = summary      # for marl_step_preprocess
    config.marl = dict(yaml_dict.get("marl") or {})   # carried for recovery

    # AReaL 官方传法（countdown 同款）：workflow 用可导入字符串，实例会被
    # RolloutController 转成类名丢弃、由 rollout worker 用 workflow_kwargs
    # 重新实例化——kwargs 必须自足且 JSON 安全（dataclass/str/int/dict）。
    workflow_kwargs = dict(
        marl_spec={"experiment": args.experiment, "seed": int(args.seed),
                   "yaml_dict_marl": yaml_dict.get("marl") or {}},
        tokenizer=config.tokenizer_path,
        journal_dir=run_dir,
        concurrency=int((yaml_dict.get("marl") or {}).get(
            "workflow_concurrency", 4)),
        max_group_retries=int((yaml_dict.get("marl") or {}).get(
            "max_group_retries", 3)),
        seed=int(args.seed))

    with PPOTrainer(config, train_dataset=dataset) as trainer:
        # r14: do NOT install the fallback compute_advantages wrapper here —
        # the patched rl_trainer already calls marl_step_preprocess in the
        # train loop; running both audits the same batch twice and the
        # second pass sees an already-consumed batch (strings dropped by
        # design) and trips the manifest gate.  The patch is verified at
        # bootstrap (STAGE 0 dry-run); install_step_preprocessing stays
        # available for unpatched CPU/test environments only.
        trainer.train(workflow="marl.backends.areal.workflow.MarlGroupWorkflow",
                      workflow_kwargs=workflow_kwargs)

    print("[marl-areal] train done")
    return 0


def install_step_preprocessing(trainer) -> None:
    """Fallback wiring when the upstream patch is NOT applied.

    Preferred path: ``patch/rl_trainer_marl_team_equal.patch`` calls
    ``marl_step_preprocess`` inside the train loop (with the empty-batch
    skip).  Without the patch this wrapper installs the same preprocessing on
    ``actor.compute_advantages``; the empty-batch skip (ppo_update +
    step_lr_scheduler) can NOT be expressed here, so a zero-token step would
    run a zero-advantage update — the patch is required for correctness.
    """
    import marl.backends.areal.train as _self
    actor = trainer.actor
    if getattr(actor, "_marl_preprocessing_installed", False):
        raise RuntimeError("marl step preprocessing already installed")
    original = actor.compute_advantages

    def compute_advantages_with_marl_scaling(rollout_batch, **kwargs):
        config = trainer.config
        is_empty = _self.marl_step_preprocess(
            rollout_batch, config,
            global_step=int(getattr(trainer, "global_step", 0)))
        if is_empty and os.environ.get("MARL_AREAL_REQUIRE_PATCH", "1") == "1":
            raise RuntimeError(
                "empty step batch: the upstream patch "
                "patch/rl_trainer_marl_team_equal.patch is required to skip "
                "ppo_update/LR-scheduler; refusing a zero-advantage update")
        return original(rollout_batch, **kwargs)

    actor.compute_advantages = compute_advantages_with_marl_scaling
    actor._marl_preprocessing_installed = True


if __name__ == "__main__":
    raise SystemExit(main())
