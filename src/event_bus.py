import asyncio
from dataclasses import dataclass
from typing import Any, Callable, Coroutine, Dict, List, Type, TypeVar, Union

EventHandler = Callable[["Event"], Union[Coroutine[Any, Any, None], None]]
EventType = TypeVar("EventType", bound="Event")

@dataclass
class Event:
    """Base event type for event-driven communication."""

@dataclass
class PredictionRequest(Event):
    input_tensor: Any
    response_future: asyncio.Future

@dataclass
class LocalUpdateEvent(Event):
    node_id: str
    round_index: int
    weights: Dict[str, Any]

@dataclass
class GlobalModelUpdated(Event):
    weights: Dict[str, Any]
    round_index: int

@dataclass
class DriftDetected(Event):
    node_id: str
    round_index: int
    error_value: float

@dataclass
class ModelSerialized(Event):
    output_path: str

class EventBus:
    def __init__(self) -> None:
        self._subscribers: Dict[Type[Event], List[EventHandler]] = {}

    def subscribe(self, event_type: Type[EventType], handler: EventHandler) -> None:
        self._subscribers.setdefault(event_type, []).append(handler)

    async def publish(self, event: Event) -> None:
        handlers = self._subscribers.get(type(event), [])
        if not handlers:
            return
        await asyncio.gather(*(self._maybe_await(handler(event)) for handler in handlers))

    async def _maybe_await(self, result: Union[Coroutine[Any, Any, None], None]) -> None:
        if asyncio.iscoroutine(result):
            await result
