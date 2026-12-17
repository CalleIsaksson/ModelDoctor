"""Stateless HTTP entry point for ModelDoctor's hosted hybrid."""

import argparse
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from threading import BoundedSemaphore

from src.modeldoctor.api.web_service import MAX_UPLOAD_BYTES, ModelDoctorService, PROJECT_DIR


PAIR_PATH = "/api/compare-uploads"
MAX_PAIR_BYTES = 2 * MAX_UPLOAD_BYTES + 1024 * 1024
SITE_ORIGINS = (
    "https://modeldoctor-lab.tommy491567.chatgpt.site",
    "https://modeldoctor-lab.mysticmacaw64.chatgpt.site",
)


class HostedHybridHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, service, origins, in_flight, **kwargs):
        self.service = service
        self.origins = origins
        self.in_flight = in_flight
        super().__init__(*args, **kwargs)

    def setup(self):
        self.request.settimeout(15)
        super().setup()

    def log_message(self, format, *args):
        # A diagnosis is ephemeral. In particular, never log filenames, URLs or uploads.
        return

    def _reply(self, status, value=None, *, preflight=False):
        data = b"" if value is None else json.dumps(value, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        origin = self.headers.get("Origin")
        self.send_header("Vary", "Origin")
        if origin in self.origins:
            self.send_header("Access-Control-Allow-Origin", origin)
            if preflight:
                self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Access-Control-Max-Age", "600")
        self.end_headers()
        if data:
            self.wfile.write(data)

    def do_GET(self):
        if self.path not in {"/", "/healthz"}:
            return self._reply(404, {"error": "Endpoint saknas."})
        ready = self.service.paired_model_available()
        self._reply(200 if ready else 503, {"api_version": 1, "ready": ready, "mode": "hybrid"})

    def do_OPTIONS(self):
        if self.path != PAIR_PATH or self.headers.get("Origin") not in self.origins:
            return self._reply(403, {"error": "Anropet måste komma från ModelDoctors hemsida."})
        self._reply(204, preflight=True)

    def do_POST(self):
        if self.path != PAIR_PATH:
            return self._reply(404, {"error": "Endpoint saknas."})
        if self.headers.get("Origin") not in self.origins:
            return self._reply(403, {"error": "Anropet måste komma från ModelDoctors hemsida."})
        if self.headers.get_content_type() != "application/json":
            return self._reply(415, {"error": "Använd application/json."})
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_PAIR_BYTES:
            return self._reply(413, {"error": "Välj två CSV-filer på högst 5 MB vardera."})
        if not self.in_flight.acquire(blocking=False):
            return self._reply(429, {"error": "Modellservern analyserar en annan körning. Försök igen om en stund."})
        try:
            if not self.service.paired_model_available():
                return self._reply(503, {"error": "Hybridmodellen är inte tillgänglig just nu."})
            try:
                payload = json.loads(self.rfile.read(length))
            except (ValueError, UnicodeError, TimeoutError, RecursionError):
                return self._reply(400, {"error": "Uppladdningen kunde inte läsas. Kontrollera båda CSV-filerna."})
            try:
                result = self.service.analyze_upload_pair(payload)
            except ValueError as error:
                return self._reply(400, {"error": str(error)})
            except Exception as error:
                logging.error("Hybrid inference failed (%s).", type(error).__name__)
                return self._reply(500, {"error": "Modellanalysen kunde inte slutföras."})
            self._reply(200, result)
        finally:
            self.in_flight.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    parser.add_argument("--origin", action="append", default=[], help="Additional permitted frontend origin.")
    parser.add_argument("--gpu", action="store_true", help="Use the local CUDA adapter.")
    parser.add_argument("--experimental-llama", action="store_true", help="Enable the frozen Llama research models.")
    args = parser.parse_args()
    if args.experimental_llama and not args.gpu:
        import torch
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    service = ModelDoctorService(cpu=not args.gpu, quantize=args.gpu,
                                 hybrid_model_dir=PROJECT_DIR / "models/modeldoctor_hybrid_v2",
                                 hybrid_telemetry_freeze=PROJECT_DIR / "research/results/paired_evidence_v1/freeze.json",
                                 experimental_llama=args.experimental_llama)
    if not service.paired_model_available():
        parser.error("The trained hybrid artifacts are missing.")
    origins = frozenset((*SITE_ORIGINS, *args.origin))
    with ThreadingHTTPServer((args.host, args.port), partial(HostedHybridHandler, service=service,
                                                            origins=origins, in_flight=BoundedSemaphore(1))) as server:
        print(f"ModelDoctor hybrid: http://{args.host}:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
