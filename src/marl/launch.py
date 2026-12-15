"""torchrun entry for the 8-GPU layout (spec §9.1):

    torchrun --standalone --nproc_per_node=8 -m marl.launch

Ranks 0-1 are DDP trainers (LoRA r=16 alpha=32, BF16, grad clip 1.0); ranks
2-7 are rollout workers, one vLLM ``AsyncLLM`` each with TP=1.  Generation
requests travel rank0 -> workers and results return the same way over
``torch.distributed`` point-to-point object messages (gloo group); gradient
allreduce runs on a dedicated NCCL subgroup.  Rank 0 owns collection, credit,
checkpointing and policy publication; resume reads the last committed
checkpoint's sampler cursor.  Restart/backoff lives in scripts/launch_8gpu.sh.

Both trainer ranks run the identical update on the identical batch (DDP
averages the identical gradients); trainable parameters are re-broadcast from
rank 0 after every optimizer step so the ranks can never drift.
"""

import os

_local_rank = int(os.environ.get("LOCAL_RANK", "0"))
# bind each rank to its own GPU before torch/vllm are imported anywhere
os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(_local_rank))

import asyncio
import pickle
import queue
import threading

import torch
import torch.distributed as dist

from marl.config import resolve_config


def _send_obj(obj, dst: int, tag: int) -> None:
    data = pickle.dumps(obj)
    size = torch.tensor([len(data)], dtype=torch.int64)
    dist.send(size, dst=dst, tag=tag)
    payload = torch.tensor(list(data), dtype=torch.uint8)
    dist.send(payload, dst=dst, tag=tag + 1)


def _recv_obj(src: int, tag: int):
    size = torch.zeros(1, dtype=torch.int64)
    dist.recv(size, src=src, tag=tag)
    payload = torch.zeros(int(size.item()), dtype=torch.uint8)
    dist.recv(payload, src=src, tag=tag + 1)
    return pickle.loads(bytes(payload.tolist()))


def _worker_idx() -> int:
    """0-based rollout worker index for this rank."""
    return dist.get_rank() - 2


# ---------------------------------------------------------------------------
# rollout worker (ranks 2..N-1)
# ---------------------------------------------------------------------------


def run_worker(cfg, nccl_group) -> None:
    from marl.rollout.engine import VllmEngine

    idx = _worker_idx()
    vllm_cfg = dict(cfg.rollout.vllm)
    engine = VllmEngine(
        tokenizer_revision=vllm_cfg.get("model", ""),
        model=vllm_cfg.get("model", ""),
        engine_kwargs={
            "tensor_parallel_size": vllm_cfg.get("tensor_parallel_size", 1),
            "max_num_seqs": vllm_cfg.get("max_num_seqs", 16),
            "dtype": vllm_cfg.get("dtype", "bfloat16"),
            "enable_lora": vllm_cfg.get("enable_lora", True),
            "max_lora_rank": vllm_cfg.get("max_lora_rank", 16),
            "gpu_memory_utilization": vllm_cfg.get("gpu_memory_utilization", 0.85),
        },
        enable_lora=vllm_cfg.get("enable_lora", True),
        max_lora_rank=vllm_cfg.get("max_lora_rank", 16))
    print(f"[worker {idx}] vLLM engine up on GPU {_local_rank}", flush=True)
    req_tag = 2000 + 10 * idx
    res_tag = 3000 + 10 * idx
    while True:
        message = _recv_obj(src=0, tag=req_tag)
        kind = message.get("kind")
        if kind == "shutdown":
            print(f"[worker {idx}] shutdown", flush=True)
            return
        if kind == "register_adapter":
            engine.register_adapter(message["version"], message["adapter_path"])
            _send_obj({"ok": True}, dst=0, tag=res_tag)
            continue
        chunk = asyncio.run(engine.generate(message["request"]))
        _send_obj(chunk, dst=0, tag=res_tag)


# ---------------------------------------------------------------------------
# rollout client (trainer rank 0's asyncio-facing engine)
# ---------------------------------------------------------------------------


class DistRolloutClient:
    """Routes GenerationRequests to worker ranks; one pipeline thread per
    worker keeps all workers busy concurrently."""

    def __init__(self, n_workers: int, loop: asyncio.AbstractEventLoop):
        self.n_workers = n_workers
        self.loop = loop
        self._queues: list = [queue.Queue() for _ in range(n_workers)]
        self._counter = 0
        self._counter_lock = threading.Lock()
        self._futures: dict = {}
        for idx in range(n_workers):
            threading.Thread(target=self._pipeline, args=(idx,), daemon=True,
                             name=f"rollout-pipe-{idx}").start()

    def _next_worker(self) -> int:
        with self._counter_lock:
            idx = self._counter % self.n_workers
            self._counter += 1
        return idx

    def _pipeline(self, idx: int) -> None:
        req_tag = 2000 + 10 * idx
        res_tag = 3000 + 10 * idx
        while True:
            token, message = self._queues[idx].get()
            if message.get("kind") == "shutdown":
                _send_obj(message, dst=2 + idx, tag=req_tag)
                return
            try:
                _send_obj(message, dst=2 + idx, tag=req_tag)
                reply = _recv_obj(src=2 + idx, tag=res_tag)
                self.loop.call_soon_threadsafe(
                    self._settle, token, reply, None)
            except Exception as exc:   # keep the pipeline alive on errors
                self.loop.call_soon_threadsafe(
                    self._settle, token, None,
                    RuntimeError(f"worker {idx} failed: {exc}"))

    def _settle(self, token, reply, error) -> None:
        future = self._futures.pop(token, None)
        if future is not None and not future.done():
            if error is not None:
                future.set_exception(error)
            else:
                future.set_result(reply)

    def _dispatch(self, message: dict) -> asyncio.Future:
        idx = self._next_worker()
        token = f"w{idx}-{self._counter}"
        future = self.loop.create_future()
        self._futures[token] = future
        self._queues[idx].put((token, message))
        return future

    async def generate(self, request):
        reply = await self._dispatch({"kind": "generate", "request": request})
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def register_adapter(self, version: str, adapter_path: str) -> None:
        await self._dispatch({"kind": "register_adapter", "version": version,
                              "adapter_path": adapter_path})

    def shutdown(self) -> None:
        for idx in range(self.n_workers):
            self._queues[idx].put((None, {"kind": "shutdown"}))


# ---------------------------------------------------------------------------
# trainer ranks (0 = orchestrator, 1 = DDP peer)
# ---------------------------------------------------------------------------


def _broadcast_trainable(model, src: int = 0, group=None) -> None:
    for p in model.parameters():
        if p.requires_grad:
            dist.broadcast(p.data, src=src, group=group)


def _manifest_or_fixture_tasks(cfg):
    from marl.cli import fixture_tasks
    manifest = cfg.benchmark.train_manifest or ""
    candidate = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "manifests", cfg.benchmark.name, "train.jsonl")
    path = manifest if manifest and os.path.exists(manifest) else candidate
    if os.path.exists(path):
        from marl.data.manifest import read_manifest
        from marl.types import TaskSpec
        return [TaskSpec(
            task_id=r.task_id, domain=r.domain, split=r.split,
            source_revision=r.source_revision,
            evaluator_revision=r.grader_ref,
            public_input=r.extra.get("public_input", r.extra),
            private_eval_ref=r.public_ref, extra=r.extra)
            for r in read_manifest(path)]
    return fixture_tasks(cfg, max(16, cfg.rollout.problems_per_update * 4))


def run_trainer_zero(cfg, nccl_group, world_size: int) -> None:
    from marl.cli import _assigner_for, _roles, build_adapter, build_run_config
    from marl.runtime.episode import TeamRunner
    from marl.runtime.renderer import HashTokenizer, HFTokenizer
    from marl.rollout.group_collector import GroupCollector, TaskSampler
    from marl.training.batch import BatchBuilder
    from marl.training.checkpoint import CheckpointStore, PolicyStore

    device = "cuda"
    tok = (HFTokenizer(cfg.rollout.vllm["model"])
           if cfg.rollout.engine == "vllm" else HashTokenizer())
    tasks = _manifest_or_fixture_tasks(cfg)
    adapter = build_adapter(cfg)
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    client = DistRolloutClient(n_workers=world_size - 2, loop=loop)
    engine = client if cfg.rollout.engine == "vllm" else \
        _fixture_engine(cfg, tok)
    runner = TeamRunner(adapter, engine, tok, build_run_config(cfg))
    collector = GroupCollector(runner, {"run_id": cfg.run.get("run_id", "run")},
                               concurrency=4)
    sampler = TaskSampler(tasks, seed=cfg.training.seed)
    assigner = _assigner_for(cfg)
    builder = BatchBuilder(lambda_graph=cfg.training.graph_coef,
                           advantage_mode=cfg.training.advantage)
    run_dir = cfg.run.get("run_dir", "runs")
    os.makedirs(run_dir, exist_ok=True)
    store = CheckpointStore(run_dir)
    policy_store = PolicyStore(run_dir)

    from marl.training.trainer import LoRAPpoTrainer
    trainer = LoRAPpoTrainer(
        model_name_or_path=cfg.rollout.vllm["model"], tokenizer=tok,
        lr=cfg.training.lr, clip_epsilon=cfg.training.clip_epsilon,
        objective=cfg.training.objective, kl_coef=cfg.training.kl_coef,
        grad_clip=cfg.training.grad_clip,
        microbatch_spans=cfg.training.microbatch_spans,
        world_size=2, lora=cfg.training.lora, device=device)
    import torch.nn.parallel as parallel
    trainer.model = parallel.DistributedDataParallel(
        trainer.model, process_group=nccl_group)
    _broadcast_trainable(trainer.model.module, src=0, group=nccl_group)
    policy_version = policy_store.current_version()

    # resume
    latest = store.load_latest()
    if latest is not None:
        sampler.load_state(latest.get("sampler_state", {}))
        trainer.update_count = int(latest.get("update_index", 0))
        print(f"[trainer] resumed from {latest.get('update_index')} updates")

    try:
        for _ in range(cfg.training.updates):
            batch_tasks = sampler.next_tasks(cfg.rollout.problems_per_update)
            groups = loop.run_until_complete(collector.collect_complete_groups(
                tasks=batch_tasks, attempts=cfg.rollout.attempts_per_problem,
                version=policy_version, team_size=cfg.runtime.team_size,
                budget=cfg.budget_spec(),
                terminal_mode=cfg.runtime.submission_mode,
                chunk_tokens=cfg.runtime.chunk_tokens,
                communication=cfg.runtime.communication, roles=_roles(cfg),
                base_seed=cfg.runtime.seed + trainer.update_count,
                token_cost_coef=cfg.training.token_cost_coef))
            if not groups:
                print("[trainer] no valid groups this update; skipping")
                continue
            advantage_map = assigner.assign_many(groups)
            batch = builder.from_groups(groups, advantage_map)
            batch.metadata["group_ids"] = [g.group_id for g, _ in groups]
            _send_obj(batch, dst=1, tag=5000)
            result = trainer.update(batch)
            _broadcast_trainable(trainer.model.module, src=0, group=nccl_group)
            ckpt = store.commit(result, sampler_state=sampler.state())
            adapter_dir = os.path.join(ckpt, "adapter")
            trainer.model.module.save_pretrained(adapter_dir)
            revision = result.adapter_revision
            policy_store.publish(revision, adapter_path=adapter_dir)
            loop.run_until_complete(
                client.register_adapter(revision, adapter_dir))
            policy_version = policy_store.current_version()
            print(f"[trainer] update {result.update_index}: "
                  f"loss={result.loss:.6f} rev={revision}", flush=True)
    finally:
        client.shutdown()
        _send_obj(None, dst=1, tag=5000)


def run_trainer_peer(nccl_group) -> None:
    """Rank 1: identical updates on the identical batch; params re-synced
    from rank 0 after every step."""
    from marl.config import resolve_config
    cfg = resolve_config(overrides=_config_override())
    from marl.runtime.renderer import HashTokenizer, HFTokenizer
    from marl.training.trainer import LoRAPpoTrainer
    import torch.nn.parallel as parallel

    tok = (HFTokenizer(cfg.rollout.vllm["model"])
           if cfg.rollout.engine == "vllm" else HashTokenizer())
    trainer = LoRAPpoTrainer(
        model_name_or_path=cfg.rollout.vllm["model"], tokenizer=tok,
        lr=cfg.training.lr, clip_epsilon=cfg.training.clip_epsilon,
        objective=cfg.training.objective, kl_coef=cfg.training.kl_coef,
        grad_clip=cfg.training.grad_clip,
        microbatch_spans=cfg.training.microbatch_spans,
        world_size=2, lora=cfg.training.lora, device="cuda")
    trainer.model = parallel.DistributedDataParallel(
        trainer.model, process_group=nccl_group)
    _broadcast_trainable(trainer.model.module, src=0, group=nccl_group)
    while True:
        batch = _recv_obj(src=0, tag=5000)
        if batch is None:
            print("[peer] shutdown", flush=True)
            return
        trainer.update(batch)
        _broadcast_trainable(trainer.model.module, src=0, group=nccl_group)


def _fixture_engine(cfg, tok):
    from marl.cli import build_scripted_engine, fixture_tasks
    return build_scripted_engine(cfg, fixture_tasks(cfg, 8), tok,
                                 cfg.runtime.team_size)


def _config_override() -> dict:
    import yaml
    path = os.environ["MARL_CONFIG"]
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if world_size < 4:
        raise RuntimeError("launch expects >=4 ranks (2 trainers + >=2 workers)")
    nccl_group = dist.new_group(ranks=list(range(world_size)), backend="nccl")
    cfg = resolve_config(overrides=_config_override())

    if rank == 0:
        run_trainer_zero(cfg, nccl_group, world_size)
    elif rank == 1:
        run_trainer_peer(nccl_group)
    else:
        run_worker(cfg, nccl_group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
