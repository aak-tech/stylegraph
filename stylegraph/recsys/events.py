"""Event stream for click/purchase events. Production: Kafka (confluent-kafka).
Fallback: in-process queue with the same producer/consumer interface, used to
demonstrate near-real-time feature updates (popularity counters) locally."""
from __future__ import annotations

import json
import queue
from collections import Counter

from stylegraph.config import settings


class InMemoryEventBus:
    def __init__(self):
        self.q: queue.Queue = queue.Queue()

    def produce(self, topic: str, event: dict) -> None:
        self.q.put((topic, json.dumps(event)))

    def consume(self, max_events: int = 1000) -> list[dict]:
        out = []
        while not self.q.empty() and len(out) < max_events:
            _, raw = self.q.get_nowait()
            out.append(json.loads(raw))
        return out


class KafkaEventBus:  # pragma: no cover - needs live Kafka
    def __init__(self, topic_default: str = "interactions"):
        from confluent_kafka import Consumer, Producer

        self.producer = Producer({"bootstrap.servers": settings.kafka_bootstrap})
        self.consumer = Consumer({"bootstrap.servers": settings.kafka_bootstrap,
                                  "group.id": "stylegraph", "auto.offset.reset": "earliest"})
        self.consumer.subscribe([topic_default])

    def produce(self, topic: str, event: dict) -> None:
        self.producer.produce(topic, json.dumps(event).encode())
        self.producer.flush()

    def consume(self, max_events: int = 1000) -> list[dict]:
        out = []
        while len(out) < max_events:
            msg = self.consumer.poll(0.1)
            if msg is None:
                break
            if not msg.error():
                out.append(json.loads(msg.value()))
        return out


def get_event_bus():
    if settings.kafka_bootstrap:
        try:
            return KafkaEventBus()
        except Exception as exc:  # pragma: no cover
            print(f"[events] Kafka unavailable ({exc}); using in-memory bus")
    return InMemoryEventBus()


def update_popularity(events: list[dict], counters: Counter | None = None) -> Counter:
    """Near-real-time feature update: streaming popularity counters that feed
    the re-ranker's item_popularity feature between batch retrains."""
    counters = counters or Counter()
    for e in events:
        if e.get("event") in {"click", "purchase"}:
            counters[e["item_id"]] += 1
    return counters
