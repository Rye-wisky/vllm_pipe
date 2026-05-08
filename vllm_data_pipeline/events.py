from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(slots=True)
class PipelineEvent:
    name: str
    payload: dict[str, Any]
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class EventBus:
    def __init__(self) -> None:
        self.events: list[PipelineEvent] = []
        self.counters: Counter[str] = Counter()

    def publish(self, name: str, **payload: Any) -> None:
        self.events.append(PipelineEvent(name=name, payload=payload))
        self.counters[name] += 1

    def summary(self) -> dict[str, int]:
        return dict(self.counters)
