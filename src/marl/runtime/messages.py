"""Team-internal messaging (spec §2, §4.1 step 3).

- ``message(to, text)`` immediately puts the message body (with a
  ``message_id``) into each recipient inbox; the effect event is committed once.
- Delivery to a member that is currently generating only bumps the unread
  count; the body becomes readable on the next ``read_messages``.
- First arrival wakes an ``IDLE`` member.
- ``read_messages()`` returns and marks the earliest up-to-16 unread bodies;
  ``check_notifications()`` only reports counts — bodies require explicit reads.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Optional


MAX_BATCH_READ = 16


@dataclass
class Message:
    message_id: str
    from_actor: str                   # actor public name or "system"
    to_actor: Optional[str]           # None => broadcast to unfinished teammates
    text: str
    artifact_refs: list = field(default_factory=list)   # immutable artifact ids
    seq: int = -1                     # reducer order when sent
    content_ref: str = ""             # stable content hash (graph evidence)


@dataclass
class InboxState:
    unread: list = field(default_factory=list)    # Message, earliest first
    read: list = field(default_factory=list)
    buffered_unread: int = 0          # arrivals while the member was generating
    last_delivery_seq: int = -1       # for reducer wake bookkeeping


class TeamMessageBus:
    """In-team message service; the only channel shared between members."""

    def __init__(self, team_id: str, actor_names: list, communication: bool = True,
                 reducer=None, wake_callback=None):
        self.team_id = team_id
        self.actor_names = list(actor_names)
        self.communication = communication
        self._reducer = reducer       # optional EventReducer for delivery events
        self.wake_callback = wake_callback
        self._inboxes: dict = {n: InboxState() for n in self.actor_names}
        self._all: list = []
        self._ids = itertools.count(1)

    # -- sending ------------------------------------------------------------
    def send(self, from_actor: str, to: Optional[str], text: str,
             artifact_refs: Optional[list] = None):
        """Deliver now. Returns ``(message, delivered_names)`` — one broadcast
        is one model tool call, deliveries are logged separately (spec §4.2).
        First arrival wakes an IDLE member via ``wake_callback``."""
        if not self.communication:
            return None, []
        msg = Message(
            message_id=f"m{next(self._ids)}",
            from_actor=from_actor,
            to_actor=to,
            text=text,
            artifact_refs=list(artifact_refs or []),
            content_ref=_content_ref(text, artifact_refs),
        )
        self._all.append(msg)
        recipients = [to] if to else [n for n in self.actor_names if n != from_actor]
        delivered = []
        for name in recipients:
            if name not in self._inboxes or name == from_actor:
                continue
            inbox = self._inboxes[name]
            inbox.unread.append(msg)
            inbox.buffered_unread += 1
            inbox.last_delivery_seq = self._reducer.next_seq() if self._reducer else -1
            delivered.append(name)
            if self.wake_callback is not None:
                self.wake_callback(name)
        return msg, delivered

    # -- receiving ----------------------------------------------------------
    def pending_count(self, actor: str) -> int:
        if actor not in self._inboxes:
            return 0
        return len(self._inboxes[actor].unread)

    def has_arrivals(self, actor: str) -> bool:
        return self.pending_count(actor) > 0

    def drain_notifications(self, actor: str) -> int:
        """Return and clear the arrival counter (unread count added to the
        current request's post-completion notice, spec §4.1 step 3)."""
        if actor not in self._inboxes:
            return 0
        n = self._inboxes[actor].buffered_unread
        self._inboxes[actor].buffered_unread = 0
        return n

    def check_notifications(self, actor: str) -> int:
        """Only the count — bodies need an explicit read (spec §2)."""
        return self.pending_count(actor)

    def read_messages(self, actor: str, max_messages: int = MAX_BATCH_READ):
        """Return and mark the earliest up-to-16 unread bodies as read."""
        inbox = self._inboxes.get(actor)
        if inbox is None:
            return []
        batch, inbox.unread = inbox.unread[:max_messages], inbox.unread[max_messages:]
        inbox.read.extend(batch)
        return list(batch)

    def mark_all_read_for_finish(self, actor: str) -> None:
        inbox = self._inboxes.get(actor)
        if inbox:
            inbox.read.extend(inbox.unread)
            inbox.unread = []

    # -- audit --------------------------------------------------------------
    def all_messages(self) -> list:
        return list(self._all)

    def deliveries_of(self, message_id: str) -> list:
        out = []
        for name, inbox in self._inboxes.items():
            for m in inbox.read:
                if m.message_id == message_id:
                    out.append({"reader": name, "message_id": message_id})
        return out

    def was_read_by(self, message_id: str, actor: str) -> bool:
        inbox = self._inboxes.get(actor)
        if inbox is None:
            return False
        return any(m.message_id == message_id for m in inbox.read)


def _content_ref(text: str, artifact_refs) -> str:
    import hashlib, json
    payload = json.dumps({"text": text, "refs": list(artifact_refs or [])},
                         ensure_ascii=False, sort_keys=True)
    return "msg:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
