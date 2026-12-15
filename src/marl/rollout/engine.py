"""Rollout engines (spec §3, §5.2, §9.1).

``RolloutEngine`` is the single generation entry point.  Two implementations:

- ``ScriptedEngine``: deterministic rule-based generation for fixtures, tests
  and CPU smoke runs.  Scripts are per-actor text pieces; pieces longer than
  the request cap are truncated and the remainder re-queued so continuation
  chunks exercise the same-decision prefix path.
- ``VllmEngine``: production path.  Token-in/token-out via ``AsyncLLM.generate``
  with ``SamplingParams`` and a per-version ``LoRARequest``; returns sampled
  token ids plus behavior logprobs (spec §5.2).  vLLM is imported lazily.

Engine/gateway failures raise ``InfraError`` so the runtime classifies the
episode as an infrastructure failure and the group is resampled (spec §4.2).
"""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Optional, Protocol, runtime_checkable

from marl.envs.base import InfraError
from marl.runtime.renderer import STOP_TOKEN_IDS
from marl.types import FinishReason, GenerationChunk, GenerationRequest


@runtime_checkable
class RolloutEngine(Protocol):
    async def generate(self, request: GenerationRequest) -> GenerationChunk: ...


class ScriptedEngine:
    """Deterministic scripted policy.

    ``scripts`` maps actor name -> list of pieces.  A piece is either a plain
    string or ``{"text": ..., "split_at": k}`` to force a mid-action chunk
    break (used to test cross-chunk tool commits).  All behavior logprobs are
    0.0; the scripted policy is not a training signal source.
    """

    def __init__(self, tokenizer, scripts: dict, policy_version: str = "scripted-v0",
                 stop_token_ids: Optional[list] = None):
        self.tokenizer = tokenizer
        self.scripts = {name: list(pieces) for name, pieces in scripts.items()}
        self.policy_version = policy_version
        self.stop_token_ids = list(stop_token_ids or STOP_TOKEN_IDS)
        self._pending: dict = {name: deque() for name in self.scripts}
        self._cursor: dict = {name: 0 for name in self.scripts}

    def _next_piece(self, actor: str):
        """Return ``(token_ids, emit_stop, forced_break)`` or None when the
        script is done.  The pending queue holds re-queued continuation
        remainders; ``forced_break`` marks a mid-action split so the runtime
        sees LENGTH_CAP (same-decision continuation, spec §4.1 step 4)."""
        queue = self._pending[actor]
        if queue:
            ids, emit_stop = queue.popleft()
            return ids, emit_stop, False
        idx = self._cursor[actor]
        script = self.scripts.get(actor, [])
        if idx >= len(script):
            return None
        self._cursor[actor] = idx + 1
        piece = script[idx]
        if isinstance(piece, dict):
            text = piece.get("text", "")
            split_at = piece.get("split_at")
            ids = self.tokenizer.encode(text)
            if split_at is not None and split_at < len(ids):
                queue.append((ids[split_at:], False))   # remainder re-queued
                return ids[:split_at], False, True      # force a LENGTH_CAP break
            return ids, True, False
        return self.tokenizer.encode(piece), True, False

    async def generate(self, request: GenerationRequest) -> GenerationChunk:
        piece = self._next_piece(request.actor_id)
        stop_ids = request.sampling.get("stop_token_ids", self.stop_token_ids)
        cap = request.max_new_tokens
        if piece is None:
            return GenerationChunk(
                request_id=request.request_id,
                decision_id=request.decision_id,
                actor_id=request.actor_id,
                policy_version=self.policy_version,
                prefix_token_ids_ref=request.prefix_token_ids_ref,
                sampled_token_ids=[],
                behavior_logprobs=[],
                finish_reason=FinishReason.ENGINE_STOP,
                visible_refs=request.visible_refs,
                sampling=request.sampling)
        ids, emit_stop, forced_break = piece
        tokens = list(ids)
        if emit_stop:
            tokens = tokens + [stop_ids[0]]
        finish = FinishReason.ENGINE_STOP
        if forced_break or len(tokens) > cap:
            overflow = tokens[cap:]
            if overflow:
                self._pending[request.actor_id].appendleft((overflow, False))
            tokens = tokens[:cap]
            finish = FinishReason.LENGTH_CAP
        return GenerationChunk(
            request_id=request.request_id,
            decision_id=request.decision_id,
            actor_id=request.actor_id,
            policy_version=self.policy_version,
            prefix_token_ids_ref=request.prefix_token_ids_ref,
            sampled_token_ids=tokens,
            behavior_logprobs=[0.0] * len(tokens),
            finish_reason=finish,
            visible_refs=request.visible_refs,
            sampling=request.sampling)


class VllmEngine:
    """vLLM token-in/token-out worker client (lazy import; spec §5.2, §9.1).

    ``worker_endpoints`` lists AsyncLLM server URLs; alternatively a local
    ``AsyncLLM`` is constructed from ``engine_kwargs``.  Sampling is frozen to
    temperature=1, top_p=1, min_p=0, no top-k or penalties; stop tokens come
    from the request so real stop-token sampling information is preserved.
    """

    def __init__(self, tokenizer_revision: str, model: str,
                 worker_endpoints: Optional[list] = None,
                 engine_kwargs: Optional[dict] = None,
                 enable_lora: bool = True, max_lora_rank: int = 16):
        self.model = model
        self.tokenizer_revision = tokenizer_revision
        self.worker_endpoints = worker_endpoints or []
        self.engine_kwargs = engine_kwargs or {}
        self.enable_lora = enable_lora
        self.max_lora_rank = max_lora_rank
        self._adapter_paths: dict = {}      # policy_version -> adapter dir
        self._client = None

    def register_adapter(self, policy_version: str, adapter_path: str) -> None:
        self._adapter_paths[policy_version] = adapter_path

    async def _ensure_client(self):
        if self._client is not None:
            return self._client
        try:
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.v1.engine.async_llm import AsyncLLM
        except Exception as exc:  # pragma: no cover - requires vllm install
            raise InfraError(f"vLLM unavailable: {exc}") from exc
        args = AsyncEngineArgs(model=self.model, **self.engine_kwargs)
        self._client = AsyncLLM.from_engine_args(args)
        return self._client

    async def generate(self, request: GenerationRequest) -> GenerationChunk:
        client = await self._ensure_client()
        try:
            from vllm import SamplingParams
            from vllm.lora.request import LoRARequest
        except Exception as exc:  # pragma: no cover
            raise InfraError(f"vLLM unavailable: {exc}") from exc
        sampling = request.sampling
        params = SamplingParams(
            temperature=sampling.get("temperature", 1.0),
            top_p=sampling.get("top_p", 1.0),
            min_p=sampling.get("min_p", 0.0),
            top_k=sampling.get("top_k", -1),
            max_tokens=request.max_new_tokens,
            stop_token_ids=sampling.get("stop_token_ids") or None,
            logprobs=1,                     # behavior logprob of the sampled token
            seed=request.seed,
        )
        lora_request = None
        if self.enable_lora and request.policy_version in self._adapter_paths:
            lora_request = LoRARequest(
                lora_name=request.policy_version,
                lora_int_id=abs(hash(request.policy_version)) % (10 ** 9) + 1,
                lora_path=self._adapter_paths[request.policy_version])
        try:
            generator = client.generate(
                prompt_token_ids=request.prompt_token_ids,
                sampling_params=params,
                request_id=request.request_id,
                lora_request=lora_request)
            result = None
            async for delta in generator:
                result = delta
        except Exception as exc:
            raise InfraError(f"vLLM generate failed: {exc}") from exc
        if result is None or not getattr(result.outputs, "__len__", lambda: 0)():
            raise InfraError("vLLM returned no output")
        output = result.outputs[0]
        token_ids = list(output.token_ids)
        behavior_logprobs = []
        if output.logprobs:
            for step in output.logprobs:
                # logprob of the actually sampled token at this step
                if step:
                    behavior_logprobs.append(next(iter(step.values())).logprob)
                else:
                    raise InfraError("lost logprob: empty step distribution")
        if len(behavior_logprobs) != len(token_ids):
            raise InfraError("lost logprob: length mismatch with sampled tokens")
        finish = FinishReason.ENGINE_STOP
        if output.finish_reason == "length":
            finish = FinishReason.LENGTH_CAP
        return GenerationChunk(
            request_id=request.request_id,
            decision_id=request.decision_id,
            actor_id=request.actor_id,
            policy_version=request.policy_version,
            prefix_token_ids_ref=request.prefix_token_ids_ref,
            sampled_token_ids=token_ids,
            behavior_logprobs=behavior_logprobs,
            finish_reason=finish,
            visible_refs=request.visible_refs,
            sampling=request.sampling)
