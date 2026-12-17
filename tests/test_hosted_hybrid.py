from contextlib import closing
import http.client
from functools import partial
from http.server import ThreadingHTTPServer
import json
from threading import BoundedSemaphore, Thread
import unittest
from unittest.mock import Mock, patch

from src.modeldoctor.api.hosted_hybrid import HostedHybridHandler, MAX_PAIR_BYTES, PAIR_PATH
from src.modeldoctor.api.web_service import ModelDoctorService


ORIGIN = "https://modeldoctor.example"


class UploadedPairTests(unittest.TestCase):
    def test_ephemeral_pair_uses_existing_comparison_without_a_store(self):
        service = ModelDoctorService(hybrid_model_dir="fixture")
        pair = {"architecture": "FNN", "metric_name": "accuracy", "trusted_reference": True,
                "reference": {"csv": "reference", "config": {"learning_rate": .1}}, "target": {"csv": "target"}}
        with (
            patch.object(service, "paired_model_available", return_value=True),
            patch.object(service, "_compare_runs", return_value={"source": "catboost"}) as compare,
        ):
            self.assertEqual(service.analyze_upload_pair(pair), {"source": "catboost"})
            reference, target, reference_id, target_id = compare.call_args.args
            self.assertEqual((reference["csv"], target["csv"], reference_id, target_id),
                             ("reference", "target", "reference", "target"))
            self.assertEqual(reference["config"]["learning_rate"], .1)
            self.assertEqual(target["config"], {})
            self.assertIsNone(service.run_store)
            compare.reset_mock()
            for bad in ({"trusted_reference": False}, {"architecture": ["FNN"]}, {"target": {"csv": "target", "config": []}}):
                with self.assertRaises(ValueError):
                    service.analyze_upload_pair({**pair, **bad})
            compare.assert_not_called()


class HostedEndpointTests(unittest.TestCase):
    def setUp(self):
        self.service = Mock()
        self.service.paired_model_available.return_value = True
        self.service.analyze_upload_pair.return_value = {"api_version": 1, "category": "hyperparameter_fault", "source": "catboost"}
        self.capacity = BoundedSemaphore(1)
        handler = partial(HostedHybridHandler, service=self.service, origins={ORIGIN}, in_flight=self.capacity)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join, 2)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path=PAIR_PATH, *, origin=ORIGIN, headers=None, body=None):
        with closing(http.client.HTTPConnection(*self.server.server_address, timeout=3)) as client:
            client.request(method, path, body=body, headers={"Origin": origin, **(headers or {})})
            response = client.getresponse()
            data = response.read()
            return response.status, response.getheader("Access-Control-Allow-Origin"), json.loads(data) if data else None

    def test_only_the_allowed_origin_can_submit_and_results_are_not_stored(self):
        self.assertEqual(self.request("OPTIONS")[:2], (204, ORIGIN))
        post = {"headers": {"Content-Type": "application/json"}, "body": '{"reference": {}, "target": {}}'}
        self.assertEqual(self.request("POST", origin="https://other.example", **post)[:2], (403, None))
        status, origin, data = self.request("POST", **post)
        self.assertEqual((status, origin, data["source"]), (200, ORIGIN, "catboost"))
        self.service.analyze_upload_pair.assert_called_once_with({"reference": {}, "target": {}})
        self.assertEqual(self.request("GET", "/api/runs")[0], 404)

    def test_payload_limits_and_busy_state(self):
        headers = {"Content-Type": "application/json"}
        self.assertEqual(self.request("POST", body="{}", headers={**headers, "Content-Length": str(MAX_PAIR_BYTES + 1)})[0], 413)
        self.assertEqual(self.request("POST", body="{", headers=headers)[0], 400)
        with self.capacity:
            self.assertEqual(self.request("POST", body="{}", headers=headers)[0], 429)
        self.service.analyze_upload_pair.assert_not_called()
