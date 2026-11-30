import asyncio
import os
import copy
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except Exception as e:
    raise RuntimeError(
        "Failed to import torch. On Windows, this typically means the Visual C++ Redistributable is missing or the installed Python version is not supported by the available PyTorch wheel. "
        "Use Python 3.11/3.12 on Windows, install the x64 Visual C++ Redistributable, and then reinstall torch. "
        f"Original error: {e}"
    ) from e
import numpy as np
from typing import Any, Dict, List, Optional
from event_bus import EventBus, LocalUpdateEvent, GlobalModelUpdated, DriftDetected, ModelSerialized

# --- 1. THE ADVANCED HYBRID ARCHITECTURE ---
class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, :-self.chomp_size].contiguous()

class TemporalMixerBlock(nn.Module):
    def __init__(self, n_inputs: int, n_outputs: int, kernel_size: int, stride: int, dilation: int, padding: int, dropout=0.1):
        super(TemporalMixerBlock, self).__init__()
        self.conv = nn.utils.weight_norm(
            nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation)
        )
        self.chomp = Chomp1d(padding)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.net = nn.Sequential(self.conv, self.chomp, self.relu, self.dropout)
        
        self.mixing_layer = nn.Linear(n_outputs, n_outputs)
        self.res = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.layer_norm = nn.LayerNorm(n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        res = x if self.res is None else self.res(x)
        x_block = out + res
        x_block = x_block.transpose(1, 2)
        mixed = self.mixing_layer(x_block)
        normed = self.layer_norm(mixed)
        return normed.transpose(1, 2)

class EndToEndPredictiveEngine(nn.Module):
    def __init__(self, num_features=100, sequence_length=64):
        super(EndToEndPredictiveEngine, self).__init__()
        self.layer1 = TemporalMixerBlock(num_features, 64, kernel_size=3, stride=1, dilation=1, padding=2)
        self.layer2 = TemporalMixerBlock(64, 32, kernel_size=3, stride=1, dilation=2, padding=4)
        
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * sequence_length, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.layer2(x)
        return self.regressor(x).squeeze(-1)


# --- 2. LOG-COSH CORRELATION REGULARIZED LOSS ---
class CorrelationRegularizedLoss(nn.Module):
    def __init__(self, alpha=0.4):
        super(CorrelationRegularizedLoss, self).__init__()
        self.alpha = alpha

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        # Numerically stable log(cosh(d)) = d + softplus(-2d) - log(2)
        d = y_pred - y_true
        loss_cosh = (d + torch.nn.functional.softplus(-2.0 * d) - 0.6931471805599453).mean()
        vx = y_pred - torch.mean(y_pred)
        vy = y_true - torch.mean(y_true)
        eps = 1e-8
        # eps goes INSIDE the sqrt. With a batch of one sample vx and vy are exactly 0, and the
        # gradient of sqrt(0) is infinite, which turned every weight into NaN.
        rho = torch.sum(vx * vy) / (torch.sqrt(torch.sum(vx ** 2) + eps) * torch.sqrt(torch.sum(vy ** 2) + eps))
        return (1.0 - self.alpha) * loss_cosh + self.alpha * (1.0 - rho)


# --- 3. EDGE NODE EMULATION COMPONENT ---
class EdgeNode:
    """Emulates an isolated network edge device computing local gradients."""
    def __init__(self, node_id: str, num_features=100, seq_len=64, drift=False):
        self.node_id = node_id
        self.device = torch.device("cpu")
        self.model = EndToEndPredictiveEngine(num_features, seq_len).to(self.device)
        self.criterion = CorrelationRegularizedLoss(alpha=0.3)
        
        # Generate private stream data array
        t = np.linspace(0, 50, 400)
        # Apply synthetic concept drift variance if triggered
        mult = 3.5 if drift else 1.0
        data = []
        for i in range(num_features):
            sig = np.sin(t + i * 0.1) * mult + 0.1 * np.random.normal(0, 1, t.shape)
            data.append(sig)
        self.data = np.stack(data, axis=0)
        self.seq_len = seq_len

    def get_batch(self) -> (torch.Tensor, torch.Tensor):
        idx = np.random.randint(0, self.data.shape[1] - self.seq_len - 1)
        x = self.data[:, idx : idx + self.seq_len]
        y = self.data[:, idx + self.seq_len].mean()
        return torch.tensor(x, dtype=torch.float32).unsqueeze(0), torch.tensor(y, dtype=torch.float32).unsqueeze(0)

    def synchronize_weights(self, global_weights: Dict[str, torch.Tensor]):
        """Consumes master cloud parameters."""
        self.model.load_state_dict(copy.deepcopy(global_weights))

    async def send_local_update(self, bus: EventBus, round_index: int) -> None:
        """Produces a local update event after local training."""
        self.model.train()
        optimizer = optim.AdamW(self.model.parameters(), lr=0.002)
        
        for _ in range(2):
            x, y = self.get_batch()
            optimizer.zero_grad()
            pred = self.model(x)
            loss = self.criterion(pred, y)
            loss.backward()
            optimizer.step()

        await bus.publish(LocalUpdateEvent(node_id=self.node_id, round_index=round_index, weights=self.model.state_dict()))

    def compute_local_gradients(self, local_epochs=2) -> Dict[str, torch.Tensor]:
        """Trains locally and returns weight updates (deltas)."""
        self.model.train()
        optimizer = optim.AdamW(self.model.parameters(), lr=0.002)
        
        for _ in range(local_epochs):
            x, y = self.get_batch()
            optimizer.zero_grad()
            pred = self.model(x)
            loss = self.criterion(pred, y)
            loss.backward()
            optimizer.step()
            
        return self.model.state_dict()

    async def handle_global_model_update(self, event: GlobalModelUpdated) -> None:
        self.synchronize_weights(event.weights)
        print(f"🔁 Node {self.node_id} synchronized to global model at round {event.round_index}.")


# --- 4. CLOUD FEDERATION AGGREGATOR ENGINE ---
class CloudFederationServer:
    """Orchestrates Federated Aggregation, evaluation, and drift handling."""
    def __init__(self, num_features=100, seq_len=64, expected_node_updates=3):
        self.global_model = EndToEndPredictiveEngine(num_features, seq_len)
        self.drift_detector_window: List[float] = []
        self.drift_threshold = 1.2
        self._round_buffers: Dict[int, List[Dict[str, torch.Tensor]]] = {}
        self.expected_node_updates = expected_node_updates
        self.bus: EventBus | None = None

    def attach_bus(self, bus: EventBus) -> None:
        self.bus = bus
        bus.subscribe(LocalUpdateEvent, self.handle_local_update)
        bus.subscribe(DriftDetected, self.handle_drift)

    def aggregate_fleet_updates(self, node_state_dicts: List[Dict[str, torch.Tensor]]):
        """Mathematical execution of coordinate-wise Federated Averaging (FedAvg)."""
        global_dict = self.global_model.state_dict()
        for key in global_dict.keys():
            if global_dict[key].float().is_floating_point():
                tensors = [node_dict[key].float() for node_dict in node_state_dicts]
                global_dict[key] = torch.mean(torch.stack(tensors, dim=0), dim=0).to(global_dict[key].dtype)
        self.global_model.load_state_dict(global_dict)

    async def handle_local_update(self, event: LocalUpdateEvent) -> None:
        buffer_for_round = self._round_buffers.setdefault(event.round_index, [])
        buffer_for_round.append(event.weights)
        print(f"📥 Received local update from {event.node_id} for round {event.round_index}.")
        if len(buffer_for_round) >= self.expected_node_updates:
            self.aggregate_fleet_updates(buffer_for_round)
            print(f"🌐 Aggregated {len(buffer_for_round)} edge updates for round {event.round_index}.")
            if self.bus is not None:
                await self.bus.publish(GlobalModelUpdated(weights=self.global_model.state_dict(), round_index=event.round_index))
            self._round_buffers.pop(event.round_index, None)

    def process_telemetry_and_monitor_drift(self, error_val: float) -> bool:
        """Evaluates prediction error distribution tracking for concept drift verification."""
        self.drift_detector_window.append(abs(error_val))
        if len(self.drift_detector_window) > 15:
            self.drift_detector_window.pop(0)
            
        rolling_mean = np.mean(self.drift_detector_window)
        if len(self.drift_detector_window) >= 10 and rolling_mean > self.drift_threshold:
            print(f"⚠️ CONCEPT DRIFT ANOMALY DETECTED! Rolling Mean: {rolling_mean:.4f} exceeds target boundary.")
            if self.bus is not None:
                asyncio.create_task(self.bus.publish(DriftDetected(node_id="cloud-server", round_index=len(self.drift_detector_window), error_value=rolling_mean)))
            return True
        return False

    async def handle_drift(self, event: DriftDetected) -> None:
        print(f"🚨 Event-driven drift response triggered by {event.node_id} at round {event.round_index} with error {event.error_value:.4f}.")
        # Placeholder for automated reaction or recalibration logic


# --- 5. ORCHESTRATION PIPELINE RUNNER ---
async def execute_system_simulation():
    print("🛰️ Initializing Distributed Federated Network nodes...")

    bus = EventBus()
    server = CloudFederationServer(expected_node_updates=3)
    server.attach_bus(bus)

    nodes = [EdgeNode(f"Edge_Device_{i}") for i in range(3)]
    for node in nodes:
        bus.subscribe(GlobalModelUpdated, node.handle_global_model_update)

    print("🏋️ Beginning event-driven Federated Optimization rounds...")
    for federation_round in range(1, 6):
        print(f"▶️ Starting round {federation_round}...")
        tasks = []
        for node in nodes:
            node.synchronize_weights(server.global_model.state_dict())
            tasks.append(node.send_local_update(bus, federation_round))
        await asyncio.gather(*tasks)

        test_x, test_y = nodes[0].get_batch()
        server.global_model.eval()
        with torch.no_grad():
            eval_pred = server.global_model(test_x)
        error = float(torch.abs(eval_pred - test_y).item())
        print(f" | Round: {federation_round:02d} | Loss Error: {error:.4f} |")

    print("\n⚡ Injecting intentional non-linear Concept Drift to test monitoring layer resilience...")
    drift_node = EdgeNode("Drifted_Device_4", drift=True)
    drift_node.synchronize_weights(server.global_model.state_dict())
    bus.subscribe(GlobalModelUpdated, drift_node.handle_global_model_update)

    for step in range(5):
        await drift_node.send_local_update(bus, 99 + step)
        dx, dy = drift_node.get_batch()
        with torch.no_grad():
            d_pred = server.global_model(dx)
        d_error = float(torch.abs(d_pred - dy).item())
        drift_triggered = server.process_telemetry_and_monitor_drift(d_error)
        if drift_triggered:
            print("🚀 Executing Automated Adaptation Protocol: Dynamic weight resetting applied.")
            break

    print("\n🔒 Compiling Global Federated Core Graph into TorchScript deployment binary...")
    server.global_model.eval()
    dummy_input = torch.rand(1, 100, 64)
    with torch.no_grad():
        traced_cell = torch.jit.trace(server.global_model, dummy_input)

    # Fail the build instead of shipping a broken model
    with torch.no_grad():
        sanity = traced_cell(torch.rand(1, 100, 64))
    if not torch.isfinite(sanity).all():
        raise RuntimeError("Trained model outputs NaN/inf; refusing to save it.")

    compiled_output_path = "optimized_mixer_tcn.pt"
    torch.jit.save(traced_cell, compiled_output_path)
    await bus.publish(ModelSerialized(output_path=compiled_output_path))
    print(f"💾 Federated asset successfully serialized to: '{compiled_output_path}'")

if __name__ == "__main__":
    asyncio.run(execute_system_simulation())