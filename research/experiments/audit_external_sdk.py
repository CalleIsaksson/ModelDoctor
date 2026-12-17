"""Reproduce independently reported PyTorch incidents through the local HTTP API."""

import copy
import json
import threading
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn import functional as F

from examples.pytorch_runs import diagnose
from modeldoctor_client import Run
from modeldoctor_client.step_probe import StepProbe
from src.modeldoctor.storage.run_store import RunStore
from src.modeldoctor.api.web_server import Handler, PilotHTTPServer
from src.modeldoctor.api.web_service import ModelDoctorService


class SimilarityRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.GRU(8, 8, batch_first=True)

    def forward(self, sample):
        encoded, _ = self.encoder(sample)
        return encoded.mean(1)


def ranking_loss(model, inputs, targets, *, broken):
    anchor, positive, negative = [model(part) for part in inputs.unbind(1)]
    scores = torch.stack([F.cosine_similarity(anchor, positive), F.cosine_similarity(anchor, negative)])
    if broken:
        scores = scores.detach().requires_grad_()
    return F.margin_ranking_loss(*scores, targets, margin=0.5)


def train(incident, seed, endpoint, outbox, *, broken=False, repeat=False):
    torch.manual_seed(seed)
    if incident == "detached-ranking-scores":
        inputs = torch.randn(96, 3, 3, 8)
        inputs[:, 1] = inputs[:, 0] + inputs[:, 1] * 0.6
        targets = torch.ones(96)
        model = SimilarityRanker()
        architecture, loss_name = "RNN", "margin_ranking"
        objective = partial(ranking_loss, broken=broken)
    else:
        inputs = torch.randn(96, 1, 8, 8)
        targets = (inputs[:, :, :, :4].mean((1, 2, 3)) > inputs[:, :, :, 4:].mean((1, 2, 3))).long()
        if incident == "cleared-gradients":
            model = nn.Sequential(nn.Conv2d(1, 4, 3), nn.ReLU(), nn.Flatten(), nn.Linear(144, 2))
            architecture = "CNN"
        else:
            model = nn.Sequential(nn.Flatten(), nn.Linear(64, 12), nn.ReLU(), nn.Linear(12, 2))
            architecture = "FNN"
        loss_name = "cross_entropy"

        def objective(model, inputs, targets):
            return F.cross_entropy(model(inputs), targets)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.12)
    if incident == "stale-optimizer":
        model = copy.deepcopy(model)
        if not broken:
            optimizer = torch.optim.SGD(model.parameters(), lr=0.12)
    probe = StepProbe(model)
    run = Run(f"{incident}-{seed}-{'fault' if broken else 'repeat' if repeat else 'reference'}",
              project=incident, dataset=f"generated fixed split, seed {seed}", architecture=architecture,
              metric_name="loss", endpoint=endpoint, data_dir=outbox, timeout=5,
              step_probe=True, config={"loss": loss_name})
    with run:
        for epoch in range(4):
            model.train()
            order = torch.randperm(64, generator=torch.Generator().manual_seed(seed + epoch + 100 * repeat))
            for batch in order.split(16):
                optimizer.zero_grad(set_to_none=True)
                objective(model, inputs[batch], targets[batch]).backward()
                if incident == "cleared-gradients" and broken:
                    optimizer.zero_grad(set_to_none=True)
                with probe.measure():
                    optimizer.step()
            model.eval()
            with torch.no_grad():
                # Evaluate the same objective with the autograd workaround disabled.
                validate = partial(ranking_loss, broken=False) if loss_name == "margin_ranking" else objective
                run.log(epoch, train_loss=validate(model, inputs[:64], targets[:64]).item(),
                        val_loss=validate(model, inputs[64:], targets[64:]).item(),
                        signals={**probe.end_epoch(), "adjusted_lr": optimizer.param_groups[0]["lr"]})
    if not run.flush(timeout=5):
        raise RuntimeError(run.last_error or "Could not send measured run.")
    return run.run_id


def main():
    torch.set_num_threads(1)
    incidents = ("detached-ranking-scores", "stale-optimizer", "cleared-gradients")
    results = []
    with TemporaryDirectory() as directory:
        root = Path(directory)
        service = ModelDoctorService(cpu_telemetry=True, run_store=RunStore(root / "runs.sqlite3"))
        with PilotHTTPServer(("127.0.0.1", 0), partial(Handler, service=service)) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            endpoint = f"http://127.0.0.1:{server.server_port}"
            try:
                for incident in incidents:
                    for seed in (11, 23, 41):
                        options = (incident, seed, endpoint, root / "outbox")
                        reference = train(*options)
                        for broken in (True, False):
                            target = train(*options, broken=broken, repeat=not broken)
                            result = diagnose(endpoint, reference, target)
                            results.append({
                                "incident": incident, "seed": seed, "condition": "fault" if broken else "control",
                                **{key: result.get(key) for key in ("status", "category", "source", "uncertainty_reason")},
                            })
            finally:
                server.shutdown()
                thread.join()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
