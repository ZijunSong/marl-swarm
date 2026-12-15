"""Prompt rendering, tokenization and action-protocol parsing (spec §2.1, §4.1, §5.2).

- The renderer produces *exact* prompt token ids for each generation request and
  records a frozen template revision so the trainer can rebuild the same input.
- Two action protocols are implemented:
    * ``native:s3_aggregation`` — ``####`` followed by an integer JSON array
      (spec §2.1 交互语义);
    * ``structured_tools`` (shared protocol, fixed version) —
      ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``.
  An unclosed ``<tool_call>`` keeps its raw tokens and interruption reason and
  is ignored until closed (spec §4.1 step 4).
- Notification notes carry only unread *counts*; bodies arrive via explicit
  ``read_messages`` (spec §2).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Optional

CHATML_TEMPLATE_REVISION = "chatml-strict-v1"

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
SPECIAL_TOKENS = {"<|im_start|>": 1, "<|im_end|>": 2, "<|pad|>": 0}
STOP_TOKEN_IDS = [SPECIAL_TOKENS[IM_END]]


# ---------------------------------------------------------------------------
# Tokenizers
# ---------------------------------------------------------------------------


class TokenizerProtocol:
    name = "base"
    revision = "0"

    def encode(self, text: str) -> list:
        raise NotImplementedError

    def decode(self, ids: list) -> str:
        raise NotImplementedError


class HashTokenizer(TokenizerProtocol):
    """Deterministic word-level tokenizer (no deps) for fixtures, tests and CPU
    smoke runs.  Special chatml markers map to reserved ids so engines can stop
    on a real token id.  Word ids use md5 so they are stable across processes.

    The tokenizer is *invertible* for text encoded through this instance: the
    runtime accumulates ``decision_text`` by decoding sampled tokens and then
    parses actions (``####`` / ``<tool_call>``) out of that text, so decode
    must reproduce the encoded pieces exactly (id classes are disjoint:
    specials 0-2, whitespace 4-12, words 16+)."""

    name = "hash-v1"
    revision = "hash-v1"

    def __init__(self, vocab_size: int = 65536):
        self.vocab_size = vocab_size
        self._inv: dict = {}          # id -> exact piece (this instance)

    def encode(self, text: str) -> list:
        ids = []
        for piece in re.findall(r"<\|im_start\|>|<\|im_end\|>|<\|pad\|>|[^\s]+|\s+", text):
            if piece in SPECIAL_TOKENS:
                ids.append(SPECIAL_TOKENS[piece])
            elif piece.isspace():
                # collapse whitespace into a single id per whitespace run length
                i = 4 + (min(len(piece), 8))
                self._inv[i] = piece
                ids.append(i)
            else:
                digest = hashlib.md5(piece.encode("utf-8")).digest()
                i = 16 + (int.from_bytes(digest[:4], "big") % self.vocab_size)
                self._inv[i] = piece
                ids.append(i)
        return ids

    def decode(self, ids: list) -> str:
        static = {v: k for k, v in SPECIAL_TOKENS.items()}
        out = []
        for i in ids:
            if i in self._inv:
                out.append(self._inv[i])
            elif i in static:
                out.append(static[i])
            elif 4 <= i <= 12:
                out.append(" " * (i - 4 if i < 12 else 8))
            else:
                out.append(f"<w{i}>")
        return "".join(out)


class HFTokenizer(TokenizerProtocol):
    """Frozen transformers tokenizer (lazy import).  The chat template is the
    tokenizer's own and both its revision and the tokenizer revision are
    recorded into traces (spec §5.2)."""

    def __init__(self, model_name_or_path: str, revision: str = "main"):
        from transformers import AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(model_name_or_path, revision=revision,
                                                  trust_remote_code=True)
        self.name = "hf"
        self.revision = getattr(self._tok, "revision", revision) or revision
        self.model_name = model_name_or_path

    @classmethod
    def from_raw(cls, tok, model_name_or_path: str = ""):
        """Wrap an already-loaded HF tokenizer object into the marl protocol
        (AReaL RPC path loads its own tokenizer; the runtime still needs
        ``name``/``revision`` provenance — do NOT reload from disk)."""
        obj = cls.__new__(cls)
        obj._tok = tok
        obj.name = "hf"
        obj.revision = getattr(tok, "revision", None) or "unknown"
        obj.model_name = model_name_or_path or getattr(
            tok, "name_or_path", "")
        return obj

    def encode(self, text: str) -> list:
        return list(self._tok.encode(text, add_special_tokens=False))

    def decode(self, ids: list) -> str:
        return self._tok.decode(ids, skip_special_tokens=False)

    def apply_chat_template(self, turns: list) -> list:
        return list(self._tok.apply_chat_template(turns, tokenize=True,
                                                  add_generation_prompt=True))


def make_tokenizer(spec: dict) -> TokenizerProtocol:
    kind = spec.get("kind", "hash")
    if kind == "hash":
        return HashTokenizer(vocab_size=spec.get("vocab_size", 65536))
    if kind == "hf":
        return HFTokenizer(spec["model"], revision=spec.get("revision", "main"))
    raise ValueError(f"unknown tokenizer kind: {kind}")


# ---------------------------------------------------------------------------
# Rendered conversation state
# ---------------------------------------------------------------------------


@dataclass
class RenderTurn:
    role: str                     # system | user | assistant
    text: str
    kind: str = "text"            # text | tool_result | notification | task | messages
    pair_with_prev: bool = False  # tool request/response kept in pairs on truncation


@dataclass
class ParsedAction:
    kind: str                     # wait | tool_call | final_answer
    closed: bool
    tool_name: Optional[str] = None
    arguments: dict = field(default_factory=dict)
    payload: Optional[str] = None   # final answer raw payload
    raw_text: str = ""
    end_offset: int = -1            # char offset where the action closed


TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
FINAL_ANSWER_RE = re.compile(r"<final_answer>\s*(\{.*?\}|\[.*?\])\s*</final_answer>", re.DOTALL)
S3_HASH_RE = re.compile(r"####\s*(\[[^\[\]]*\])")


class Renderer:
    """Per-member rendered conversation + exact prompt token ids."""

    def __init__(self, tokenizer: TokenizerProtocol, system_prompt: str,
                 tool_spec_text: str, task_public_text: str,
                 protocol: str = "structured_tools",
                 context_limit: int = 32768):
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.tool_spec_text = tool_spec_text
        self.task_public_text = task_public_text
        self.protocol = protocol
        self.context_limit = context_limit
        self.template_revision = (
            getattr(tokenizer, "revision", "unknown")
            if tokenizer.name == "hf" else CHATML_TEMPLATE_REVISION
        )

    # -- conversation -------------------------------------------------------
    @staticmethod
    def initial_turns() -> list:
        return []

    def build_system_turn(self, actor_name: str, role: str) -> RenderTurn:
        text = (f"You are {actor_name} (role: {role}) in a 3-agent team. "
                f"{self.system_prompt}\n\n{self.tool_spec_text}")
        return RenderTurn(role="system", text=text, kind="text")

    def full_prompt_text(self, turns: list, actor_name: str, role: str) -> str:
        sys_turn = self.build_system_turn(actor_name, role)
        user_task = RenderTurn(role="user", text=self.task_public_text, kind="task")
        parts = [f"{IM_START}system\n{sys_turn.text}{IM_END}\n",
                 f"{IM_START}user\n{user_task.text}{IM_END}\n"]
        for turn in turns:
            parts.append(f"{IM_START}{turn.role}\n{turn.text}{IM_END}\n")
        parts.append(f"{IM_START}assistant\n")
        return "".join(parts)

    def prompt_token_ids(self, turns: list, actor_name: str, role: str) -> list:
        text = self.full_prompt_text(turns, actor_name, role)
        if self.tokenizer.name == "hf":
            chat = [{"role": "system", "content": sys_text},
                    {"role": "user", "content": self.task_public_text}]
            chat += [{"role": t.role, "content": t.text} for t in turns]
            sys_text = self.build_system_turn(actor_name, role).text
            try:
                return self.tokenizer.apply_chat_template(chat)
            except Exception:
                return self.tokenizer.encode(text)
        return self.tokenizer.encode(text)

    def append_observation(self, turns: list, text: str, kind: str = "tool_result",
                           pair_with_prev: bool = False) -> None:
        turns.append(RenderTurn(role="user", text=text, kind=kind,
                                pair_with_prev=pair_with_prev))

    def append_assistant(self, turns: list, text: str) -> None:
        turns.append(RenderTurn(role="assistant", text=text, kind="text"))

    def notification_note(self, unread_count: int) -> str:
        return (f"[notification] You have {unread_count} unread message(s). "
                f"Call read_messages to see bodies.")

    # -- truncation (spec §5.2: drop oldest full tool interactions in pairs) --
    def truncate_turns(self, turns: list, token_budget: int) -> list:
        sys_ids = self.tokenizer.encode(
            self.build_system_turn("", "").text + self.task_public_text)
        fixed = len(sys_ids) + 16
        kept = list(turns)
        while kept and fixed + self._turn_tokens(kept) > token_budget:
            # drop the oldest *pair* (tool request + result) or single turn
            drop = 2 if (len(kept) >= 2 and kept[0].pair_with_prev) else 1
            kept = kept[drop:]
        return kept

    def _turn_tokens(self, turns: list) -> int:
        return sum(len(self.tokenizer.encode(f"{t.role}: {t.text}")) for t in turns)

    # -- action parsing ------------------------------------------------------
    def parse_action(self, text: str) -> ParsedAction:
        if self.protocol == "native:s3_aggregation":
            return self._parse_s3_final(text)
        return self._parse_structured(text)

    def _parse_s3_final(self, text: str) -> ParsedAction:
        m = S3_HASH_RE.search(text)
        if m:
            try:
                values = json.loads(m.group(1))
                assert isinstance(values, list)
                return ParsedAction(kind="final_answer", closed=True,
                                    payload=json.dumps([int(v) for v in values]),
                                    raw_text=text, end_offset=m.end())
            except Exception:
                pass
        tc = self._parse_structured(text)
        if tc.kind != "wait":
            return tc
        return ParsedAction(kind="wait", closed=False, raw_text=text)

    def _parse_structured(self, text: str) -> ParsedAction:
        tc = TOOL_CALL_RE.search(text)
        fa = FINAL_ANSWER_RE.search(text)
        candidates = []
        if tc:
            candidates.append(("tool_call", tc))
        if fa:
            candidates.append(("final_answer", fa))
        if not candidates:
            return ParsedAction(kind="wait", closed=False, raw_text=text)
        kind, match = min(candidates, key=lambda c: c[1].start())
        try:
            payload = json.loads(match.group(1))
        except Exception:
            payload = {"_raw": match.group(1)}
        if kind == "tool_call":
            name = payload.get("name") if isinstance(payload, dict) else None
            args = payload.get("arguments", {}) if isinstance(payload, dict) else {}
            return ParsedAction(kind="tool_call", closed=True, tool_name=name,
                                arguments=args if isinstance(args, dict) else {},
                                raw_text=text, end_offset=match.end())
        return ParsedAction(kind="final_answer", closed=True,
                            payload=match.group(1), raw_text=text,
                            end_offset=match.end())

    # -- observation renderers ----------------------------------------------
    def render_tool_result(self, observation: str, env_version: Optional[str]) -> str:
        version = f" [env_version={env_version}]" if env_version else ""
        return f"[tool_result{version}] {observation}"

    def render_tool_error(self, error: str) -> str:
        return f"[tool_error] {error}"

    def render_message_bodies(self, messages) -> str:
        lines = ["[messages]"]
        for m in messages:
            refs = f" artifact_refs={list(m.artifact_refs)}" if m.artifact_refs else ""
            lines.append(f"- from {m.from_actor}: {m.text}{refs}")
        return "\n".join(lines)

    def render_final_phase_note(self) -> str:
        return ("[final_phase] The work phase has ended. Reply with your final "
                "answer now in the required format.")


def render_tool_specs(tool_specs, extra_tools=None) -> str:
    """Fixed action-protocol version header + tool descriptions (spec §8.1)."""
    lines = [f"Action protocol: structured_tools v1.",
             "Call tools with <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>.",
             "Available tools:"]
    for spec in list(tool_specs) + list(extra_tools or []):
        args = json.dumps(spec.get("parameters", {}), ensure_ascii=False)
        lines.append(f"- {spec['name']}: {spec.get('description', '')} args={args}")
    return "\n".join(lines)
