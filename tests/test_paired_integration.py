"""Optional integration check with the real, already trained native model."""

from functools import partial
import http.client
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest

from src.modeldoctor.inference.paired_inference import DEFAULT_MODEL_DIR, _load_local_dependencies
from src.modeldoctor.storage.run_store import RunStore
from src.modeldoctor.api.web_server import Handler
from src.modeldoctor.api.web_service import ModelDoctorService


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/reference_faults_v1/raw"


class PairedIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            _load_local_dependencies()
        except (ImportError, RuntimeError, OSError, AttributeError):
            raise unittest.SkipTest("Optional CatBoost dependencies are unavailable")
        if not (DEFAULT_MODEL_DIR / "model.cbm").is_file() or not (RAW / "fnn_xor__101__baseline.csv").is_file():
            raise unittest.SkipTest("Optional model or measured reference data is unavailable")

    def test_saved_runs_to_real_model_over_http(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            service = ModelDoctorService(root / "no_legacy_adapter", run_store=RunStore(root / "runs.sqlite3"))
            common = {"revision": 1, "project": "paired-fixture", "dataset": "xor-v1",
                      "architecture": "FNN", "metric_name": "accuracy", "status": "completed"}
            for run_id, filename in (("baseline", "fnn_xor__101__baseline.csv"), ("altered", "fnn_xor__101__loss_l1.csv")):
                service.ingest({**common, "run_id": run_id, "name": run_id,
                                "csv": (RAW / filename).read_text(encoding="utf-8")})
            self.assertTrue(service.status()["paired_available"])
            server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, service=service))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                def post(trusted):
                    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=20)
                    try:
                        payload = {"api_version": 1, "reference_run_id": "baseline", "target_run_id": "altered",
                                   "trusted_reference": trusted}
                        connection.request("POST", "/api/paired-analyze", json.dumps(payload),
                                           {"Content-Type": "application/json"})
                        response = connection.getresponse()
                        return response.status, json.loads(response.read())
                    finally:
                        connection.close()
                status, _ = post(False)
                self.assertEqual(status, 400)
                status, result = post(True)
                self.assertEqual(status, 200)
                self.assertEqual(result["reference_run_id"], "baseline")
                self.assertEqual(result["target_run_id"], "altered")
                self.assertIn(result["status"], {"suggestion", "uncertain"})
                if result["status"] == "suggestion":
                    self.assertIn(result["category"], {"loss_fault", "weight_fault"})
                else:
                    self.assertIsNone(result["category"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join()


if __name__ == "__main__":
    unittest.main()
