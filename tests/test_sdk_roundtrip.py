import tempfile
import threading
import unittest
from functools import partial
from pathlib import Path

import torch

from examples.pytorch_runs import diagnose, train_run
from modeldoctor_client import Run
from run_store import RunStore
from web_server import Handler, PilotHTTPServer, load_demo_runs
from web_service import ModelDoctorService


class SdkRoundTripTests(unittest.TestCase):
    def test_pytorch_diagnosis_abstention_and_rice_demo(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            service = ModelDoctorService(cpu_telemetry=True, run_store=RunStore(root / "runs.sqlite3"))
            load_demo_runs(service)
            with PilotHTTPServer(("127.0.0.1", 0), partial(Handler, service=service)) as server:
                thread = threading.Thread(target=server.serve_forever)
                thread.start()
                try:
                    endpoint = f"http://127.0.0.1:{server.server_port}"
                    options = {"endpoint": endpoint, "data_dir": root / "outbox"}
                    reference = train_run("reference", **options)
                    broken = train_run("broken", skip_update=True, **options)
                    result = diagnose(endpoint, reference, broken)
                    self.assertEqual((result["status"], result["source"], result["category"]),
                                     ("suggestion", "step_probe", "optimization_fault"))
                    self.assertEqual(result["explanation"]["step_follow_up"], "gradients_without_updates")

                    sparse = Run("curves only", project="PyTorch SDK example", dataset="synthetic split 64/32",
                                 architecture="FNN", metric_name="accuracy", timeout=5,
                                 config={"loss": "cross_entropy", "seed": 7}, **options)
                    with sparse:
                        sparse.log(0, train_loss=0.9, val_loss=1.1)
                        sparse.log(1, train_loss=0.8, val_loss=1.0)
                    self.assertTrue(sparse.flush(timeout=5))
                    result = diagnose(endpoint, reference, sparse.run_id)
                    self.assertEqual((result["status"], result["uncertainty_reason"]),
                                     ("uncertain", "missing_training_signals"))

                    result = diagnose(endpoint, "reference", "target")
                    self.assertEqual(result["category"], "loss_fault")
                    self.assertNotEqual(service.run_store.get("reference")["config"]["loss"],
                                        service.run_store.get("target")["config"]["loss"])
                    result = diagnose(endpoint, "reference", "curves-only")
                    self.assertEqual(result["uncertainty_reason"], "missing_training_signals")
                finally:
                    server.shutdown()
                    thread.join()
