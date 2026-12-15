"""Shared test helpers: team specs, renderers, scripted engines, records."""

import asyncio

from marl.envs.base import RUNTIME_TOOL_SPECS
from marl.runtime.renderer import HashTokenizer, Renderer, render_tool_specs
from marl.types import (BudgetSpec, CompleteGroup, EpisodeRecord, EpisodeStatus,
                        ScoreResult, SealedSubmission, TeamSpec, TerminalMode)


def make_spec(team_id, names, task, terminal_mode=TerminalMode.S3_MAX_FINAL,
              chunk_tokens=512, communication=True, budget=None, seed=17):
    return TeamSpec(
        run_id="tests", group_id=team_id.rsplit("-a", 1)[0], attempt_index=0,
        team_id=team_id, policy_version="scripted-v0", seed=seed,
        actor_specs=[{"actor_slot": i, "public_name": n, "role": "general"}
                     for i, n in enumerate(names)],
        budget=budget or BudgetSpec(), task=task,
        communication=communication, terminal_mode=terminal_mode,
        chunk_tokens=chunk_tokens)


def make_renderer(tok, tool_specs, task_text, protocol="structured_tools"):
    return Renderer(
        tokenizer=tok, system_prompt="",
        tool_spec_text=render_tool_specs(tool_specs, extra_tools=RUNTIME_TOOL_SPECS),
        task_public_text=task_text, protocol=protocol)


def call(name, **arguments):
    import json
    return "<tool_call>" + json.dumps(
        {"name": name, "arguments": arguments}, ensure_ascii=False) + "</tool_call>"


def make_episode_record(team_id="T", decisions=(), events=(), submission=None,
                        success=True, policy_version="p0"):
    budget = BudgetSpec(team_token_budget=100)
    spec = TeamSpec(
        run_id="tests", group_id="g", attempt_index=0, team_id=team_id,
        policy_version=policy_version, seed=1,
        actor_specs=[{"actor_slot": i, "public_name": n, "role": "general"}
                     for i, n in enumerate(["a1", "a2"])],
        budget=budget, task=None)
    return EpisodeRecord(
        spec=spec, event_manifest=list(events),
        chunk_manifest=[], decisions=list(decisions),
        submission=submission,
        score=ScoreResult(official_score=1.0 if success else 0.0,
                          success=success, status="scored", grader_version="v"),
        budget_used={}, status=EpisodeStatus.COMPLETED,
        team_generated_tokens=0)


def sealed(kind, content, team_id="T"):
    return SealedSubmission(submission_id=f"{team_id}-sub", team_id=team_id,
                            actor_slot=0, kind=kind, payload_ref="sha:test",
                            env_version=None, seq=99, content=content)


def run_coro(coro):
    return asyncio.run(coro)
