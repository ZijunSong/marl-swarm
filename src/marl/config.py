"""Config loading and three-layer merge (spec §9.3).

Layers: ``configs/runtime_defaults.yaml`` <- benchmark yaml <- experiment yaml
(experiment wins).  The merged output is stored as an explicit ``resolved``
dict so that a run archive contains no hidden defaults.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
from dataclasses import dataclass, field
from typing import Optional

import yaml

from marl.types import BudgetSpec, TerminalMode

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RUNTIME_DEFAULTS = os.path.join(REPO_ROOT, "configs", "runtime_defaults.yaml")
ROLES_DIR = os.path.join(REPO_ROOT, "configs", "roles")
GRAPH_DIR = os.path.join(REPO_ROOT, "configs", "graph")

EXPERIMENT_DIFF_FIELDS = {
    # CI guard (spec §9.3): the only fields an experiment arm may override.
    "runtime.team_size",
    "runtime.communication",
    "runtime.role_profile",
    "training.advantage",
}


@dataclass
class RuntimeConfig:
    team_size: int = 3
    communication: bool = True
    role_profile: str = "general"     # general | coding | homogeneous
    submission_mode: TerminalMode = TerminalMode.SINGLE_SUBMIT
    team_token_budget: int = 12288
    team_env_action_budget: int = 60
    team_test_exec_budget: Optional[int] = None
    max_tool_requests: int = 120
    chunk_tokens: int = 512
    max_request_tokens: int = 512
    final_answer_reserve: int = 128
    context_limit: int = 32768
    final_phase_enabled: bool = False  # s3_max_final only
    seed: int = 17


@dataclass
class RolloutConfig:
    problems_per_update: int = 4      # P
    attempts_per_problem: int = 4     # G
    max_policy_lag: int = 0
    temperature: float = 1.0
    top_p: float = 1.0
    min_p: float = 0.0
    top_k: int = -1                   # disabled (spec §5.2)
    engine: str = "scripted"          # scripted | vllm
    vllm: dict = field(default_factory=lambda: {
        "model": "Qwen/Qwen3-4B-Instruct-2507",
        "n_workers": 6,
        "tensor_parallel_size": 1,
        "max_num_seqs": 16,
        "dtype": "bfloat16",
        "enable_lora": True,
        "max_lora_rank": 16,
    })


@dataclass
class TrainingConfig:
    objective: str = "grpo_clip"      # grpo_clip | s3_icepop
    clip_epsilon: float = 0.2
    token_cost_coef: float = 0.0      # λ_cost; target benchmarks start at 0
    advantage: str = "team"           # team | collaboration_graph
    graph_coef: float = 0.25          # λ_graph
    graph_config: str = "configs/graph/default.yaml"
    ppo_epochs: int = 1
    kl_coef: float = 0.0
    updates: int = 30
    lr: float = 5e-6
    grad_clip: float = 1.0
    microbatch_spans: int = 8
    lora: dict = field(default_factory=lambda: {
        "r": 16, "alpha": 32, "dropout": 0.0,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    })
    seed: int = 17


@dataclass
class BenchmarkConfig:
    name: str = "s3_aggregation"
    train_manifest: str = ""
    dev_manifest: str = ""
    calibration_manifest: str = ""
    score_mode: str = "binary"        # official_reward | binary
    fixture_mode: bool = True         # offline fixtures until assets are staged
    assets: dict = field(default_factory=dict)


@dataclass
class ResolvedConfig:
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    run: dict = field(default_factory=lambda: {
        "run_dir": "runs",
        "experiment": "e2",
        "name": "dev",
    })
    resolved: dict = field(default_factory=dict)   # explicit merged archive

    # -- derived ------------------------------------------------------------
    def budget_spec(self) -> BudgetSpec:
        return BudgetSpec(
            team_token_budget=self.runtime.team_token_budget,
            final_answer_reserve=self.runtime.final_answer_reserve,
            team_env_action_budget=self.runtime.team_env_action_budget,
            team_test_exec_budget=self.runtime.team_test_exec_budget,
            max_tool_requests=self.runtime.max_tool_requests,
        )

    def role_prompts(self) -> dict:
        return load_role_profile(self.runtime.role_profile)

    def archive(self) -> dict:
        out = copy.deepcopy(self.resolved)
        out.setdefault("_derived", {})
        out["_derived"]["run"] = copy.deepcopy(self.run)
        return out


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_yaml_file(path: str) -> dict:
    return _load_yaml(path)


def load_role_profile(profile: str) -> dict:
    """Role prompt slots from configs/roles/{profile}.yaml (spec §8.1)."""
    path = os.path.join(ROLES_DIR, f"{profile}.yaml")
    data = _load_yaml(path)
    if not data:
        raise FileNotFoundError(f"role profile not found: {path}")
    data.setdefault("profile", profile)
    return data


def load_graph_config(path: str) -> dict:
    if not os.path.isabs(path):
        path = os.path.join(REPO_ROOT, path)
    data = _load_yaml(path)
    if not data:
        raise FileNotFoundError(f"graph config not found: {path}")
    return data


def _apply_dataclass(cls, data: dict):
    fields = {f.name for f in dataclasses.fields(cls)}
    kwargs = {}
    for k, v in (data or {}).items():
        if k in fields:
            if k == "submission_mode" and isinstance(v, str):
                v = TerminalMode(v)
            kwargs[k] = v
    return cls(**kwargs)


def resolve_config(experiment: Optional[str] = None,
                   benchmark: Optional[str] = None,
                   overrides: Optional[dict] = None,
                   runtime_defaults_path: str = RUNTIME_DEFAULTS,
                   include_defaults: bool = True) -> ResolvedConfig:
    """Merge defaults <- benchmark <- experiment <- overrides; keep explicit values."""
    layers = []
    if include_defaults:
        layers.append(_load_yaml(runtime_defaults_path))
    if benchmark:
        layers.append(_load_yaml(os.path.join(REPO_ROOT, "configs", "benchmarks", f"{benchmark}.yaml")))
    if experiment:
        layers.append(_load_yaml(os.path.join(REPO_ROOT, "configs", "experiments", f"{experiment}.yaml")))
    if overrides:
        layers.append(overrides)

    merged = {}
    for layer in layers:
        merged = _deep_merge(merged, layer)

    cfg = ResolvedConfig()
    cfg.benchmark = _apply_dataclass(BenchmarkConfig, merged.get("benchmark", {}))
    cfg.runtime = _apply_dataclass(RuntimeConfig, merged.get("runtime", {}))
    cfg.rollout = _apply_dataclass(RolloutConfig, merged.get("rollout", {}))
    cfg.training = _apply_dataclass(TrainingConfig, merged.get("training", {}))
    cfg.run.update(merged.get("run", {}))
    if experiment:
        cfg.run["experiment"] = experiment
    cfg.resolved = merged
    return cfg


def dump_resolved(cfg: ResolvedConfig, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg.archive(), f, ensure_ascii=False, indent=2, sort_keys=True)
    os.replace(tmp, path)   # atomic publish (spec §4.2)
    return path


def experiment_diff(benchmark: str, experiment: str) -> dict:
    """Fields an experiment arm changes relative to its benchmark layer.

    Used in CI to assert the diff only contains intended contrast fields
    (spec §9.3: 差分只包含当次对照要改变的字段).
    """
    bench = _load_yaml(os.path.join(REPO_ROOT, "configs", "benchmarks", f"{benchmark}.yaml"))
    exp = _load_yaml(os.path.join(REPO_ROOT, "configs", "experiments", f"{experiment}.yaml"))
    flat_bench = _flatten(bench)
    flat_exp = _flatten(exp)
    diff = {}
    for k in sorted(set(flat_bench) | set(flat_exp)):
        if flat_bench.get(k, _MISS) != flat_exp.get(k, _MISS):
            diff[k] = {"benchmark": flat_bench.get(k), "experiment": flat_exp.get(k)}
    return diff


class _Miss:
    def __eq__(self, other):
        return other is _MISS


_MISS = _Miss()


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out
