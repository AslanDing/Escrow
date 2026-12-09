"""The event queue: application events with priorities, masking and safe points.

Events come from the application (raise_event, any thread). One is delivered only at a safe
point (Mask empty); the controller may hold it up to K more tokens for a sentence end. In a
handler only events of higher priority than the one being handled are taken. A high-priority
event does not wait for an open tool-call block: the controller cuts the block back to the
implicit checkpoint at its <tool_call> and the model writes the command again afterwards.
"""

import itertools
import threading
import time
from dataclasses import dataclass, field

from escrow.abi import Delivery, Label, Prio, Registers

_ids = itertools.count(1)


@dataclass
class Event:
    src: str
    payload: str
    prio: Prio = Prio.MID
    mode: Delivery = Delivery.NOTIFY
    label: Label = Label.DATA  # USER for the user interjecting; everything else is DATA
    eid: int = field(default_factory=lambda: next(_ids))
    t_raised: float = field(default_factory=time.perf_counter)
    pos_raised: int = -1      # KV length when it was raised
    waited: int = 0           # tokens generated while it was pending
    budget: int | None = None  # handler token budget (None: the limit)


class IRQ:
    def __init__(self):
        self.queue: list[Event] = []
        self.lock = threading.Lock()

    def raise_(self, ev: Event) -> Event:
        with self.lock:
            self.queue.append(ev)
        return ev

    def __len__(self) -> int:
        with self.lock:
            return len(self.queue)

    def pick(self, regs: Registers) -> Event | None:
        """The event to deliver next (highest priority, then oldest), or None. In a handler
        only an event of strictly higher priority than the one being handled."""
        with self.lock:
            cands = [e for e in self.queue
                     if regs.event_prio is None or e.prio > regs.event_prio]
            if not cands:
                return None
            return min(cands, key=lambda e: (-int(e.prio), e.eid))

    def take(self, ev: Event) -> None:
        with self.lock:
            self.queue.remove(ev)

    def tick(self) -> None:
        """One token generated: every pending event waited one more."""
        with self.lock:
            for e in self.queue:
                e.waited += 1
