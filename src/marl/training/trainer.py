"""Trainers (spec §5.2, §9.1).

- ``ReferenceTrainer``: pure-python exact loss for CPU smoke runs, tests and
  doctor baselines; no torch dependency.
- ``LoRAPpoTrainer``: PyTorch + Transformers + PEFT path (lazy imports): one
  shared LoRA (r=16, alpha=32, dropout=0, q/k/v/o targets), BF16 with
  gradient checkpointing, AdamW, grad clip 1.0, teacher-forced forward with
  the exact ``len(x)+k-1`` row indexing, chunked log-softmax over masked
  target rows, microbatch accumulation with precomputed per-token weights,
  and the DDP ``world_size`` loss multiplier (DDP averages gradients across
  ranks; the local loss is multiplied by ``world_size`` first).
- ``LogprobDoctor``: rescores frozen-policy prompts and compares against the
  sampler's recorded logprobs; intercepts training on length mismatch,
  non-finite values, template mismatch or policy version mismatch (§5.2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from marl.training.loss import batch_loss, scoring_rows, span_loss_terms
from marl.types import TrainingBatch, UpdateResult


class TrainerProtocol:
    def update(self, batch: TrainingBatch) -> UpdateResult:
        raise NotImplementedError


@dataclass
class DoctorThresholds:
    """Server-tuned tolerances fixed after the first recorded quantiles."""
    logprob_abs_tol: float = 0.05
    rho_log_range: tuple = (math.log(0.2), math.log(5.0))
    max_mismatch_rate: float = 0.0


class LogprobDoctor:
    """Compare sampler-recorded vs trainer-rescored log p and ρ distributions."""

    def __init__(self, rescorer, thresholds: DoctorThresholds | None = None):
        self.rescorer = rescorer          # callable(span) -> list[float]
        self.thresholds = thresholds or DoctorThresholds()
        self.issues: list = []

    def check_span(self, span) -> dict:
        new_logprobs = self.rescorer(span)
        report = {"span": (span.team_id, span.decision_id), "ok": True,
                  "max_abs_diff": 0.0, "issues": []}
        if len(new_logprobs) != len(span.behavior_logprobs):
            report["ok"] = False
            report["issues"].append("length_mismatch")
            return report
        for new_lp, mu_lp in zip(new_logprobs, span.behavior_logprobs):
            if not (math.isfinite(new_lp) and math.isfinite(mu_lp)):
                report["ok"] = False
                report["issues"].append("non_finite")
                break
            diff = abs(new_lp - mu_lp)
            report["max_abs_diff"] = max(report["max_abs_diff"], diff)
        if report["ok"] and report["max_abs_diff"] > self.thresholds.logprob_abs_tol:
            report["issues"].append("logprob_divergence")
            report["ok"] = False
        return report

    def check_batch(self, batch: TrainingBatch, policy_version: str,
                    template_revision: str,
                    expected_template_revision: str) -> dict:
        self.issues = []
        n_mismatch = 0
        for span in batch.spans:
            if span.policy_version != policy_version:
                self.issues.append(
                    f"policy_version_mismatch: {span.policy_version} != {policy_version}")
                n_mismatch += 1
                continue
            report = self.check_span(span)
            if not report["ok"]:
                n_mismatch += 1
                self.issues.extend(
                    f"{span.decision_id}:{issue}" for issue in report["issues"])
        if template_revision != expected_template_revision:
            self.issues.append(
                f"template_mismatch: {template_revision} != {expected_template_revision}")
            n_mismatch += 1
        return {"ok": n_mismatch == 0, "n_spans_checked": len(batch.spans),
                "n_mismatch": n_mismatch, "issues": list(self.issues)[:200]}


class ReferenceTrainer:
    """Exact weighted loss without torch.  When ``new_logprobs_by_span`` is
    omitted, ratios default to 1 (behavior == current)."""

    def __init__(self, clip_epsilon: float = 0.2, objective: str = "grpo_clip",
                 kl_coef: float = 0.0, world_size: int = 1):
        self.clip_epsilon = clip_epsilon
        self.objective = objective
        self.kl_coef = kl_coef
        self.world_size = world_size
        self.update_count = 0

    def update(self, batch: TrainingBatch,
               new_logprobs_by_span: Optional[dict] = None) -> UpdateResult:
        if new_logprobs_by_span is None:
            new_logprobs_by_span = {i: list(span.behavior_logprobs)
                                    for i, span in enumerate(batch.spans)}
        # local loss x world_size then global average reproduces the plain
        # weighted sum under DDP's gradient averaging (spec §5.2)
        scale = 1.0 / max(1, self.world_size)
        result = batch_loss(batch, new_logprobs_by_span, self.clip_epsilon,
                            self.objective, self.kl_coef)
        loss = result["loss"] * scale * self.world_size  # == result["loss"]
        self.update_count += 1
        return UpdateResult(update_index=self.update_count, loss=loss,
                            metrics=result,
                            adapter_revision=f"reference-{self.update_count}",
                            consumed_group_ids=batch.metadata.get("group_ids", []))


class LoRAPpoTrainer:
    """torch + transformers + peft trainer (lazy import; spec §9.1)."""

    def __init__(self, model_name_or_path: str, tokenizer, lr: float = 5e-6,
                 clip_epsilon: float = 0.2, objective: str = "grpo_clip",
                 kl_coef: float = 0.0, grad_clip: float = 1.0,
                 microbatch_spans: int = 8, world_size: int = 1,
                 lora: Optional[dict] = None, use_gradient_checkpointing: bool = True,
                 device: str = "cuda"):
        import torch  # lazy: CPU environments never import this module path

        self.torch = torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM

        self.device = device
        lora = lora or {"r": 16, "alpha": 32, "dropout": 0.0,
                        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, torch_dtype=torch.bfloat16,
            trust_remote_code=True)
        lora_cfg = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"],
                              lora_dropout=lora["dropout"],
                              target_modules=lora["target_modules"],
                              task_type="CAUSAL_LM")
        self.model = get_peft_model(self.model, lora_cfg)
        if use_gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        self.model.to(device)
        self.tokenizer = tokenizer
        self.clip_epsilon = clip_epsilon
        self.objective = objective
        self.kl_coef = kl_coef
        self.grad_clip = grad_clip
        self.microbatch_spans = microbatch_spans
        self.world_size = world_size
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad], lr=lr)
        self.update_count = 0

    def _span_logprobs(self, span) -> list:
        """Teacher-forced forward over [prefix + sampled]; the k-th generated
        token is scored at logits row len(x)+k-1 (spec §5.2)."""
        torch = self.torch
        input_ids = list(span.prefix_token_ids) + list(span.sampled_token_ids)
        ids = torch.tensor([input_ids], device=self.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = self.model(input_ids=ids).logits[0]
        rows = scoring_rows(len(span.prefix_token_ids),
                            len(span.sampled_token_ids))
        logprobs = []
        chunk = 1024   # masked-target-row chunked log-softmax
        for start in range(0, len(rows), chunk):
            idx = rows[start:start + chunk]
            tokens = span.sampled_token_ids[start:start + chunk]
            sel = logits[idx]   # [m, vocab]
            log_softmax = torch.log_softmax(sel.float(), dim=-1)
            tok = torch.tensor(tokens, device=self.device)
            logprobs.extend(log_softmax.gather(1, tok[:, None])[:, 0].tolist())
        return logprobs

    def update(self, batch: TrainingBatch) -> UpdateResult:
        torch = self.torch
        self.model.train()
        total_loss = 0.0
        metrics = {"n_tokens": 0, "clipped": 0, "masked": 0,
                   "ratio_min": float("inf"), "ratio_max": float("-inf")}
        self.optimizer.zero_grad(set_to_none=True)
        for start in range(0, len(batch.spans), self.microbatch_spans):
            micro = batch.spans[start:start + self.microbatch_spans]
            micro_loss = 0.0
            for span in micro:
                new_logprobs = self._span_logprobs(span)
                terms = span_loss_terms(span, new_logprobs, self.clip_epsilon,
                                        self.objective)
                # DDP: multiply local loss by world_size before the global
                # gradient average (spec §5.2)
                micro_loss = micro_loss + terms["loss"] * self.world_size
                metrics["n_tokens"] += terms["n_tokens"]
                metrics["clipped"] += terms["clipped"]
                metrics["masked"] += terms["masked"]
                metrics["ratio_min"] = min(metrics["ratio_min"], terms["ratio_min"])
                metrics["ratio_max"] = max(metrics["ratio_max"], terms["ratio_max"])
            micro_loss.backward()
            total_loss += float(micro_loss.detach())
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad],
            self.grad_clip)
        self.optimizer.step()
        self.update_count += 1
        metrics["grad_norm"] = float(grad_norm)
        metrics["ratio_min"] = (metrics["ratio_min"]
                                if math.isfinite(metrics["ratio_min"]) else 1.0)
        metrics["ratio_max"] = (metrics["ratio_max"]
                                if math.isfinite(metrics["ratio_max"]) else 1.0)
        revision = f"lora-{self.update_count:08d}"
        return UpdateResult(update_index=self.update_count,
                            loss=total_loss / max(1, self.world_size),
                            metrics=metrics, adapter_revision=revision,
                            consumed_group_ids=batch.metadata.get("group_ids", []))

    def save_adapter(self, path: str) -> str:
        self.model.save_pretrained(path)
        return path
