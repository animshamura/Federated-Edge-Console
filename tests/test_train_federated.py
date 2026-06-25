import asyncio
import copy
import unittest
import torch
from src.train_federated import CloudFederationServer
from src.event_bus import EventBus, LocalUpdateEvent, GlobalModelUpdated

class TrainFederatedTests(unittest.TestCase):
    def test_cloud_server_aggregates_updates_and_publishes_global_model(self):
        bus = EventBus()
        server = CloudFederationServer(expected_node_updates=2)
        server.attach_bus(bus)

        published = {}

        async def on_global_model_updated(event: GlobalModelUpdated):
            published['round'] = event.round_index
            published['weights'] = event.weights

        bus.subscribe(GlobalModelUpdated, on_global_model_updated)

        base_weights = server.global_model.state_dict()
        weights_zero = {k: torch.zeros_like(v) for k, v in base_weights.items()}
        weights_two = {k: torch.full_like(v, 2.0) if v.is_floating_point() else torch.zeros_like(v) for k, v in base_weights.items()}

        async def publish_round():
            await bus.publish(LocalUpdateEvent(node_id='node-1', round_index=1, weights=weights_zero))
            self.assertNotIn('round', published)
            await bus.publish(LocalUpdateEvent(node_id='node-2', round_index=1, weights=weights_two))

        asyncio.run(publish_round())

        self.assertEqual(published['round'], 1)
        first_key = next(iter(published['weights']))
        published_weight = published['weights'][first_key]
        expected = torch.full_like(weights_zero[first_key], 1.0)
        self.assertTrue(torch.allclose(published_weight, expected))

if __name__ == '__main__':
    unittest.main()
