"""Async team runtime (spec §4.1): count-only notifications, IDLE wake,
cross-chunk tool commits (executed exactly once), silence held while a tool
is in flight, two concurrent teams isolated, duplicate-preserving
aggregation end-to-end."""

import asyncio

from marl.envs.aggregation import AggregationAdapter, generate_task
from marl.envs.exploration import ExplorationAdapter
from marl.rollout.engine import ScriptedEngine
from marl.runtime.episode import TeamEpisode, TeamRunner
from marl.runtime.renderer import HashTokenizer
from marl.types import TerminalMode

from helpers import call, make_renderer, make_spec


def _run(episode):
    return asyncio.run(episode.run())


def _tok_and_episode(spec, adapter, scripts, protocol):
    tok = HashTokenizer()
    engine = ScriptedEngine(tok, scripts)
    renderer = make_renderer(tok, adapter.tool_specs(),
                             spec.task.public_input["instruction"]
                             if isinstance(spec.task.public_input, dict)
                             else str(spec.task.public_input),
                             protocol=protocol)
    episode = TeamEpisode(spec, adapter, engine, renderer, role_prompts={})
    return tok, episode


def _agg_task(values):
    task = generate_task("agg-test", 7)
    task.extra["values"] = list(values)
    task.extra["team_size"] = 4
    return task


def _events_of(record, kind):
    return [ev for ev in record.event_manifest if ev["kind"] == kind]


def _payloads(events):
    return [ev.get("extra", {}).get("payload", {}) for ev in events]


def test_notifications_carry_counts_only():
    spec = make_spec("t-iso", ["m0", "m1", "m2", "m3"], _agg_task([11, 22, 33, 44]))
    adapter = AggregationAdapter()
    tok = HashTokenizer()
    scripts = {}
    for slot, name in enumerate(["m0", "m1", "m2", "m3"]):
        scripts[name] = [call("message", to=None, text=f"mine {slot}"),
                         call("read_messages"),
                         "#### [11, 22, 33, 44]"]
    engine = ScriptedEngine(tok, scripts)
    renderer = make_renderer(tok, adapter.tool_specs(),
                             spec.task.public_input["instruction"],
                             protocol="native:s3_aggregation")
    episode = TeamEpisode(spec, adapter, engine, renderer, role_prompts={})
    record = _run(episode)
    assert record.status.value == "completed"
    notes = _events_of(record, "notification")
    assert notes, "broadcasts during the run should produce notifications"
    for payload in _payloads(notes):
        assert isinstance(payload.get("unread"), int)
        assert "text" not in payload          # bodies need explicit reads


def test_tool_request_event_ids_commit_exactly_once():
    spec = make_spec("t-once", ["m0", "m1", "m2", "m3"], _agg_task([1, 2, 3, 4]))
    adapter = AggregationAdapter()
    tok = HashTokenizer()
    scripts = {name: [call("message", to=None, text=f"mine {slot}"),
                      call("read_messages"), "#### [1, 2, 3, 4]"]
               for slot, name in enumerate(["m0", "m1", "m2", "m3"])}
    engine = ScriptedEngine(tok, scripts)
    renderer = make_renderer(tok, adapter.tool_specs(),
                             spec.task.public_input["instruction"],
                             protocol="native:s3_aggregation")
    episode = TeamEpisode(spec, adapter, engine, renderer, role_prompts={})
    record = _run(episode)
    requests = _events_of(record, "tool_request")
    ids = [p.get("event_id") for p in _payloads(requests)]
    assert ids and all(ids.count(i) == 1 for i in ids)
    results = _events_of(record, "tool_result")
    assert len(results) >= len(ids)            # every request got a result


def test_late_message_wakes_idle_member():
    task = _agg_task([5, 6])
    task.extra["team_size"] = 2
    spec = make_spec("t-wake", ["sleeper", "sender"], task)
    adapter = AggregationAdapter()
    tok, episode = _tok_and_episode(
        spec, adapter,
        scripts={"sleeper": ["working alone"],
                 "sender": [call("message", to=None, text="wake up"),
                            "#### [5, 6]"]},
        protocol="native:s3_aggregation")
    record = _run(episode)
    wakes = [p for p in _payloads(_events_of(record, "notification"))
             if p.get("woke") == "sleeper"]
    assert wakes, "first arrival must wake an IDLE member"
    # the woken member continued with a fresh decision segment
    sleeper_events = [ev for ev in record.event_manifest
                      if ev["actor_id"] == "sleeper"
                      and ev["kind"] == "generation_chunk"]
    assert len(sleeper_events) >= 2


def test_cross_chunk_tool_executes_once():
    task = _agg_task([1, 2])
    task.extra["team_size"] = 1
    spec = make_spec("t-split", ["only"], task, chunk_tokens=8,
                     terminal_mode=TerminalMode.S3_MAX_FINAL)
    adapter = AggregationAdapter()
    tok, episode = _tok_and_episode(
        spec, adapter,
        scripts={"only": [{"text": call("read_messages"), "split_at": 4}]},
        protocol="native:s3_aggregation")
    record = _run(episode)
    reads = [p for p in _payloads(_events_of(record, "tool_request"))
             if p.get("tool") == "read_messages"]
    assert len(reads) == 1, "split call must execute exactly once"
    decision = next(d for d in record.decisions
                    if d["kind"] == "read_messages")
    assert len(decision["span_ids"]) == 2      # one call, two chunks, one id
    assert decision["trainable_token_count"] > 0


def test_silence_never_declared_while_tool_in_flight():
    class SlowAdapter(ExplorationAdapter):
        def __init__(self):
            super().__init__()
            self.release = asyncio.Event()
            self._tasks = {}

        async def step(self, env, action):
            await self.release.wait()
            return await super().step(env, action)

    task = _agg_task([0, 0])
    task.extra["team_size"] = 2
    task.domain = "s3_exploration"
    task.extra.update({"graph": {0: [1], 1: [0]}, "start": 0, "exit": 1,
                       "n_rooms": 2})
    spec = make_spec("t-inflight", ["holder", "bystander"], task,
                     terminal_mode=TerminalMode.FIRST_ENV_SUCCESS)
    adapter = SlowAdapter()
    adapter.bind_task = lambda team_id, t: None
    adapter._tasks = {"t-inflight": task}
    tok, episode = _tok_and_episode(
        spec, adapter,
        scripts={"holder": [call("look")], "bystander": []},
        protocol="structured_tools")

    async def scenario():
        await episode.setup()
        run_task = asyncio.create_task(episode.run())
        await asyncio.sleep(0.25)
        holder = episode.members["holder"]
        assert holder.state.value == "WAIT_TOOL"
        assert episode._inflight >= 1
        assert not episode.final_triggered, "silence must not fire in-flight"
        adapter.release.set()
        return await run_task

    record = asyncio.run(scenario())
    assert record.status.value == "completed"
    assert _events_of(record, "episode_end")


def test_two_concurrent_teams_are_isolated():
    adapter = AggregationAdapter()
    tok = HashTokenizer()

    def build(team_id, values):
        task = _agg_task(values)
        spec = make_spec(team_id, [f"{team_id}-m{i}" for i in range(4)], task)
        scripts = {f"{team_id}-m{s}": [
            call("message", to=None, text=f"mine {s}"),
            call("read_messages"),
            "#### " + str(sorted(values)).replace("'", "")] for s in range(4)}
        renderer = make_renderer(tok, adapter.tool_specs(),
                                 task.public_input["instruction"],
                                 protocol="native:s3_aggregation")
        engine = ScriptedEngine(tok, scripts)
        episode = TeamEpisode(spec, adapter, engine, renderer, role_prompts={})
        return episode

    async def both():
        return await asyncio.gather(build("t-A", [1, 2, 3, 4]).run(),
                                    build("t-B", [5, 6, 7, 8]).run())

    rec_a, rec_b = asyncio.run(both())
    for record, expected in ((rec_a, [1, 2, 3, 4]), (rec_b, [5, 6, 7, 8])):
        assert record.status.value == "completed"
        assert all(ev["team_id"] == record.spec.team_id
                   for ev in record.event_manifest)
        assert record.score.success
        assert record.score.detail["expected"] == expected


def test_aggregation_duplicates_preserved_end_to_end():
    spec = make_spec("t-dup", ["m0", "m1", "m2", "m3"], _agg_task([7, 7, 42, 42]))
    adapter = AggregationAdapter()
    tok = HashTokenizer()
    scripts = {name: [call("message", to=None, text=f"mine {slot}"),
                      call("read_messages"), "#### [7, 7, 42, 42]"]
               for slot, name in enumerate(["m0", "m1", "m2", "m3"])}
    engine = ScriptedEngine(tok, scripts)
    renderer = make_renderer(tok, adapter.tool_specs(),
                             spec.task.public_input["instruction"],
                             protocol="native:s3_aggregation")
    episode = TeamEpisode(spec, adapter, engine, renderer, role_prompts={})
    record = _run(episode)
    assert record.status.value == "completed"
    assert record.score.success
    assert record.score.detail["expected"] == [7, 7, 42, 42]
    # four personal finals merged into one team submission, duplicates kept
    assert record.submission.kind == "team_final_answers"
    assert len(record.submission.content) == 4
    # all generated tokens are budget-accounted
    assert record.team_generated_tokens > 0
    assert record.budget_used["generated_tokens"] == record.team_generated_tokens


def test_runner_protocol_builds_and_annotates():
    task = _agg_task([3, 9])
    task.extra.pop("team_size")
    spec = make_spec("t-runner", ["r0", "r1", "r2", "r3"], task)
    adapter = AggregationAdapter()
    tok = HashTokenizer()
    scripts = {name: ["#### [3, 9]"] for name in ["r0", "r1", "r2", "r3"]}
    engine = ScriptedEngine(tok, scripts)
    runner = TeamRunner(adapter, engine, tok,
                        {"role_prompts": {},
                         "action_protocol": "native:s3_aggregation"})
    record = asyncio.run(runner.run(spec))
    assert task.extra["team_size"] == 4
    assert record.score.success
