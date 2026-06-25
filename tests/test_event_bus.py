import asyncio
import unittest
import torch
from src.event_bus import EventBus, Event, PredictionRequest

class TestEvent(Event):
    payload: int

class EventBusTests(unittest.TestCase):
    def test_publish_subscribe(self):
        bus = EventBus()
        received = []

        async def handler(event: TestEvent):
            received.append(event.payload)

        bus.subscribe(TestEvent, handler)
        asyncio.run(bus.publish(TestEvent(payload=42)))
        self.assertEqual(received, [42])

    def test_prediction_request(self):
        bus = EventBus()

        async def handler(event: PredictionRequest):
            event.response_future.set_result(float(event.input_tensor.sum()))

        bus.subscribe(PredictionRequest, handler)

        async def publish_and_wait():
            future = asyncio.get_running_loop().create_future()
            await bus.publish(PredictionRequest(input_tensor=torch.tensor([1.0, 2.0]), response_future=future))
            return await future

        prediction = asyncio.run(publish_and_wait())
        self.assertEqual(prediction, 3.0)

if __name__ == "__main__":
    unittest.main()
