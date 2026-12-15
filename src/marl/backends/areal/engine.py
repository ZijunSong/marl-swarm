"""AReaL generation adapter (plan v2 §4.1).

``ArealRolloutEngine`` implements the existing ``RolloutEngine`` protocol by
delegating to the AReaL inference engine received inside the workflow:
``engine.agenerate(ModelRequest(input_ids=..., gconfig=...))``.

Frozen sampling (§4.1): temperature=1, top_p=1, full vocabulary, zero
penalties; the per-request seed derived from
``(seed, update, task_slot, retry, attempt, actor_slot, request_index)``
is passed into the sampler field supported by the locked version
(``GenerationHyperparameters.seed``).

Validation on every response (§4.1): real prefix preserved, token/logprob
equal lengths, finite values, per-token weight versions all equal.  Mixed
weight versions inside a team/group raise ``InfraError`` → whole-group
resample with resources accounted.  ``stop_reason`` is mapped onto the
runtime's ``FinishReason`` enum.
"""

from __future__ import annotations

import hashlib
import json
import math
from types import SimpleNamespace

from marl.envs.base import InfraError
from marl.types import FinishReason, GenerationChunk, GenerationRequest

#: (marl config key, AReaL GenerationHyperparameters key) — frozen §4.1
#: Field set verified against the real dataclass (v2.1.2 @ locked SHA,
#: areal/api/cli_args.py:172) — r9 bootstrap caught that this version has NO
#: min_p field (TypeError), so "no min_p" is enforced by absence. top_k uses
#: AReaL's own disabled convention int(1e8) (full vocabulary), not vllm's -1.
FROZEN_SAMPLING = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": int(1e8),              # AReaL disabled convention = full vocabulary
    "frequency_penalty": 0.0,
    "greedy": False,
}

_STOP_REASON_MAP = {
    "stop": FinishReason.ENGINE_STOP,        # EOS / stop token sampled
    "tool_calls": FinishReason.ENGINE_STOP,  # framework-level stop; the
                                             # runtime's action parser decides
    "length": FinishReason.LENGTH_CAP,
}


def derive_team_base_seed(seed: int, update: int, task_slot: int) -> int:
    """Mix (seed, update, task_slot) into the base seed handed to the
    collector.  The collector adds retry/attempt, and the runtime's
    ``derive_request_seed`` adds actor_slot/request_index, so the full
    §4.1 tuple (seed, update, task_slot, retry, attempt, actor_slot,
    request_index) participates in every request seed."""
    payload = json.dumps({"seed": seed, "update": update,
                          "task_slot": task_slot}, sort_keys=True)
    return int.from_bytes(
        hashlib.sha256(payload.encode()).digest()[:8], "big")


def make_gconfig(tokenizer=None, **overrides):
    """AReaL ``GenerationHyperparameters`` (real dataclass when areal is
    installed, duck-typed namespace otherwise so CPU tests run anywhere)."""
    try:
        from areal.api.cli_args import GenerationHyperparameters
    except Exception:                            # pragma: no cover - CPU tests
        GenerationHyperparameters = None
    fields = dict(FROZEN_SAMPLING)
    fields.update(overrides)
    if GenerationHyperparameters is not None:
        return GenerationHyperparameters(**fields)
    return SimpleNamespace(**fields)


def make_model_request(rid: str, input_ids: list, gconfig, tokenizer=None):
    """AReaL ``ModelRequest`` carrying real token ids (§4.1 check 2)."""
    try:
        from areal.api.io_struct import ModelRequest
    except Exception:                            # pragma: no cover - CPU tests
        ModelRequest = None
    if ModelRequest is not None:
        return ModelRequest(rid=rid, input_ids=list(input_ids),
                            gconfig=gconfig, tokenizer=tokenizer)
    return SimpleNamespace(rid=rid, input_ids=list(input_ids),
                           gconfig=gconfig, metadata={}, tokenizer=tokenizer)


def policy_version_label(engine, fallback: str = "areal-unknown") -> str:
    """Weight-version label for journal bookkeeping; the engine's own version
    counter is authoritative when exposed (AReaL ``get_version``)."""
    try:
        version = engine.get_version()
        return f"areal-weights-{int(version)}"
    except Exception:
        return fallback


class ArealRolloutEngine:
    """RolloutEngine protocol over an AReaL ``InferenceEngine``.

    The engine instance is provided per workflow episode by the framework;
    sampling is frozen; every response is validated before it may enter the
    runtime's episode bookkeeping.
    """

    def __init__(self, engine, tokenizer=None, context_limit: int = 32768,
                 expected_version: int | None = None):
        self.engine = engine
        self.tokenizer = tokenizer
        self.context_limit = context_limit
        # None = take the engine's own version on first use; a value means a
        # strict pin (weight switching closed for in-flight generation)
        self.expected_version = expected_version
        self._pinned_version: int | None = None

    # ------------------------------------------------------------------ core
    async def generate(self, request: GenerationRequest) -> GenerationChunk:
        prefix = list(request.prompt_token_ids)
        if len(prefix) > self.context_limit:
            raise InfraError(
                f"request {request.request_id} prefix {len(prefix)} exceeds "
                f"context limit {self.context_limit}")
        version = self._effective_version()
        gconfig = make_gconfig(
            max_new_tokens=request.max_new_tokens,
            n_samples=1,
            # vLLM API 校验 seed ≤ 2^63-1（int64 有符号上限）；派生 seed 是
            # sha256 8 字节 u64，会越界 400——掩到 63 位，确定性不变（§4.1）
            seed=request.seed & ((1 << 63) - 1),
            stop_token_ids=list(request.sampling.get("stop_token_ids") or []),
            # AReaL 契约：payload 的 model = f"{lora_name}-v{engine 版本}"
            #（io_struct.get_versioned_lora_name），服务端按 default_lora-v{v}
            # 注册——传裸名 "default_lora"，我们的 policy_version 标签只进日志
            lora_name="default_lora",
        )
        req = make_model_request(request.request_id, prefix, gconfig,
                                 tokenizer=self.tokenizer)
        try:
            resp = await self.engine.agenerate(req)
        except InfraError:
            raise
        except Exception as exc:               # framework/gateway failure
            raise InfraError(
                f"AReaL agenerate failed for {request.request_id}: {exc}") from exc

        # -- validation (§4.1) -------------------------------------------
        input_tokens = list(getattr(resp, "input_tokens", []) or [])
        if input_tokens and input_tokens[:len(prefix)] != prefix:
            raise InfraError(
                f"engine returned a different prefix for {request.request_id}")
        tokens = list(resp.output_tokens)
        logprobs = [float(v) for v in resp.output_logprobs]
        versions = [int(v) for v in resp.output_versions]
        if not (len(tokens) == len(logprobs) == len(versions)):
            raise InfraError(
                f"lost logprob/version alignment for {request.request_id}: "
                f"{len(tokens)} tokens, {len(logprobs)} logprobs, "
                f"{len(versions)} versions")
        if any(not math.isfinite(v) for v in logprobs):
            raise InfraError(
                f"non-finite behavior logprob for {request.request_id}")
        if self._pinned_version is None:
            self._pinned_version = versions[0] if versions else version
        if any(v != self._pinned_version for v in versions):
            mixed = sorted(set(versions))
            raise InfraError(
                f"mixed weight versions {mixed} inside request "
                f"{request.request_id} (expected {self._pinned_version})")
        if self.expected_version is not None \
                and self._pinned_version != self.expected_version:
            raise InfraError(
                f"weight version {self._pinned_version} outside the pinned "
                f"update {self.expected_version}")

        stop_reason = getattr(resp, "stop_reason", "stop")
        if stop_reason == "abort":
            raise InfraError(f"request {request.request_id} aborted")
        finish = _STOP_REASON_MAP.get(stop_reason, FinishReason.ENGINE_STOP)

        return GenerationChunk(
            request_id=request.request_id,
            decision_id=request.decision_id,
            actor_id=request.actor_id,
            policy_version=request.policy_version,
            prefix_token_ids_ref=request.prefix_token_ids_ref,
            sampled_token_ids=tokens,
            behavior_logprobs=logprobs,
            finish_reason=finish,
            visible_refs=request.visible_refs,
            sampling=dict(request.sampling))

    # --------------------------------------------------------------- helpers
    def _effective_version(self) -> int:
        if self.expected_version is not None:
            return self.expected_version
        if self._pinned_version is not None:
            return self._pinned_version
        try:
            return int(self.engine.get_version())
        except Exception:
            return 0

    @property
    def pinned_version(self) -> int | None:
        return self._pinned_version
