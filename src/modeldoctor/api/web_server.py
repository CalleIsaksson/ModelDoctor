"""Run the ModelDoctor website locally; no extra web-framework dependencies."""

import argparse
import csv
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import hmac
import os
import socket
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from src.modeldoctor.telemetry.fault_data import CURVES, DYNAMIC_FEATURES
from src.modeldoctor.api.web_service import MAX_UPLOAD_BYTES, ModelDoctorService
from src.modeldoctor.storage.run_store import RunStore


PROJECT_DIR = Path(__file__).resolve().parents[3]


class PilotHTTPServer(ThreadingHTTPServer):
    # Windows SO_REUSEADDR can silently bind two processes to the same port.
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, service, api_token=None, **kwargs):
        self.service = service
        self.api_token = api_token
        super().__init__(*args, directory=str(PROJECT_DIR / "web" / "dist"), **kwargs)

    def json_response(self, value, status=200):
        payload = json.dumps(value, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path.startswith("/api/") and path != "/api/status" and not self.authorized():
            return
        if path == "/api/status":
            self.json_response({**self.service.status(), "auth_required": bool(self.api_token)})
        elif path == "/api/runs" and self.service.run_store:
            self.json_response({"api_version": 1, "runs": self.service.run_store.list()})
        elif path.startswith("/api/runs/") and self.service.run_store:
            try:
                self.json_response(self.service.run_store.get(path.split("/")[-1]))
            except KeyError:
                self.json_response({"error": "Körningen finns inte."}, 404)
        elif self.path == "/config.js":
            payload = b'window.MODELDOCTOR_API_BASE = ""; window.MODELDOCTOR_API_ENABLED = true;'
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
        elif self.path.startswith("/api/"):
            self.json_response({"error": "Endpoint saknas."}, 404)
        else:
            super().do_GET()

    def do_POST(self):
        path = urlsplit(self.path).path
        parts = path.strip("/").split("/")
        if path not in {"/api/analyze", "/api/runs", "/api/paired-analyze", "/api/compare-uploads"} and not (len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[-1] in {"analyze", "feedback"}):
            self.json_response({"error": "Endpoint saknas."}, 404)
            return
        if self.headers.get("Content-Type", "").split(";", 1)[0] != "application/json":
            self.json_response({"error": "Skicka application/json."}, 415)
            return
        # Reject cross-origin browser writes to this local model service.
        origin = self.headers.get("Origin")
        host = self.headers.get("Host", "")
        if origin and origin not in {f"http://{host}", f"https://{host}"}:
            self.json_response({"error": "Anropet måste komma från hemsidans egen adress."}, 403)
            return
        if not self.authorized():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            limit = (2 if path == "/api/compare-uploads" else 1) * MAX_UPLOAD_BYTES + 1024 * 1024
            if not 0 < length <= limit:
                self.json_response({"error": "Filen är tom eller för stor."}, 413)
                return
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Ogiltigt analysanrop.")
            if payload.get("api_version", 1) != 1:
                raise ValueError("API-versionen stöds inte. Använd version 1.")
            if path == "/api/analyze":
                result = self.service.analyze(payload.get("csv"), payload.get("architecture", "unknown"))
            elif path == "/api/paired-analyze":
                result = self.service.analyze_paired(payload.get("reference_run_id"), payload.get("target_run_id"),
                                                     payload.get("trusted_reference"))
            elif path == "/api/compare-uploads":
                result = self.service.analyze_upload_pair(payload)
            elif path == "/api/runs":
                result = self.service.ingest(payload)
            elif self.service.run_store is None:
                raise ValueError("Körningshistoriken är inte aktiverad.")
            elif parts[-1] == "analyze":
                result = self.service.analyze_run(parts[2])
            else:
                result = self.service.run_store.feedback(parts[2], payload.get("verdict"), payload.get("note", ""))
            self.json_response(result)
        except (ValueError, TypeError, UnicodeError, KeyError) as error:
            self.json_response({"error": str(error)}, 400)
        except Exception:
            self.json_response({"error": "Analysen kunde inte slutföras. Kontrollera modellinstallationen på servern."}, 500)

    def authorized(self):
        if self.api_token and not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + self.api_token):
            self.json_response({"error": "API-nyckel krävs."}, 401)
            return False
        return True

    def do_DELETE(self):
        parts = urlsplit(self.path).path.strip("/").split("/")
        origin = self.headers.get("Origin")
        host = self.headers.get("Host", "")
        if origin and origin not in {f"http://{host}", f"https://{host}"}:
            self.json_response({"error": "Anropet måste komma från hemsidans egen adress."}, 403)
            return
        if not self.authorized():
            return
        if len(parts) != 3 or parts[:2] != ["api", "runs"] or self.service.run_store is None:
            self.json_response({"error": "Endpoint saknas."}, 404)
            return
        try:
            self.service.run_store.delete(parts[2])
            self.json_response({"deleted": True})
        except KeyError:
            self.json_response({"error": "Körningen finns inte."}, 404)


def load_demo_runs(service):
    if service.cpu_telemetry:
        raw = PROJECT_DIR / "data/cpu_telemetry_holdout_v1/demo"
        dataset, reference_file, target_file = "UCI Rice", "reference.csv", "loss.csv"
    else:
        raw = PROJECT_DIR / "data/reference_faults_v1/raw"
        dataset, reference_file, target_file = "XOR", "fnn_xor__101__baseline.csv", "fnn_xor__101__weight_zero.csv"
    common = {"project": "ModelDoctor demo", "dataset": dataset, "architecture": "FNN",
              "metric_name": "accuracy", "status": "completed", "source": "measured training example"}
    reference = (raw / reference_file).read_text(encoding="utf-8")
    target = (raw / target_file).read_text(encoding="utf-8")
    reference_config = {"loss": "cross_entropy"} if service.cpu_telemetry else {}
    target_config = {"loss": "l1_on_logits", "modeldoctor_investigate": "loss"} if service.cpu_telemetry else {}
    service.ingest({**common, "run_id": "reference", "name": "A - Reference", "csv": reference,
                    "config": reference_config})
    service.ingest({**common, "run_id": "target", "name": "B - Investigate", "csv": target,
                    "config": target_config})
    if service.cpu_telemetry:
        # Show how the same measured run looks when only its training curves were recorded.
        curves = io.StringIO(newline="")
        writer = csv.DictWriter(curves, fieldnames=("epoch", *CURVES, *DYNAMIC_FEATURES), lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: row[key] for key in ("epoch", *CURVES)}
                         for row in csv.DictReader(io.StringIO(target)))
        service.ingest({**common, "run_id": "curves-only", "name": "C - Curves only", "csv": curves.getvalue(),
                        "config": target_config})
    return service.analyze_paired("reference", "target", trusted_reference=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--paired-model-dir", type=Path)
    parser.add_argument("--hybrid-model-dir", type=Path,
                        help="Use the experimental CatBoost intervention policy for paired analysis.")
    parser.add_argument("--hybrid-adapter-dir", type=Path)
    parser.add_argument("--hybrid-telemetry-freeze", type=Path,
                        help="Add instrumented comparisons and the frozen research head when Llama is enabled.")
    parser.add_argument("--experimental-llama", action="store_true", help="Enable the frozen Llama research models.")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--cpu-telemetry", action="store_true", help="Explicitly select the default CPU telemetry route.")
    parser.add_argument("--network-telemetry", action="store_true",
                        help="Enable experimental layer and regularization suggestions for saved model summaries.")
    parser.add_argument("--no-quantization", action="store_true")
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument("--runs-db", type=Path, default=PROJECT_DIR / "runs" / "modeldoctor.sqlite3")
    storage.add_argument("--demo", action="store_true", help="Score a measured pair and open a temporary run history.")
    parser.add_argument("--once", action="store_true", help="Print the demo diagnosis and exit.")
    parser.add_argument("--disable-model", action="store_true", help="Keep logging/UI available without loading a model or using GPU memory.")
    args = parser.parse_args()
    token = os.environ.get("MODELDOCTOR_API_TOKEN")
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not token:
        parser.error("Set MODELDOCTOR_API_TOKEN before binding outside localhost. Internet deployment also requires authenticated HTTPS.")
    if args.demo and args.disable_model:
        parser.error("--demo requires model inference.")
    if args.once and not args.demo:
        parser.error("--once requires --demo.")
    if args.cpu_telemetry and (args.hybrid_model_dir or args.paired_model_dir):
        parser.error("Choose one paired model.")
    if args.hybrid_model_dir and args.paired_model_dir:
        parser.error("Choose either --hybrid-model-dir or --paired-model-dir.")
    if args.experimental_llama and not args.hybrid_model_dir:
        parser.error("--experimental-llama requires --hybrid-model-dir.")
    if args.hybrid_adapter_dir and not args.experimental_llama:
        parser.error("--hybrid-adapter-dir requires --experimental-llama.")
    if args.hybrid_telemetry_freeze and (not args.hybrid_model_dir or not args.hybrid_telemetry_freeze.is_file()):
        parser.error("--hybrid-telemetry-freeze requires an existing freeze file and --hybrid-model-dir.")
    cpu_telemetry = not (args.hybrid_model_dir or args.paired_model_dir)
    if args.network_telemetry and args.paired_model_dir:
        parser.error("--network-telemetry uses the CPU or hybrid telemetry route.")
    with ExitStack() as stack:
        database = args.runs_db
        if args.demo:
            database = Path(stack.enter_context(TemporaryDirectory(prefix="modeldoctor-"))) / "demo.sqlite3"
        service = ModelDoctorService(args.adapter_dir, args.cpu, not args.no_quantization,
                                     run_store=RunStore(database), inference_enabled=not args.disable_model,
                                     paired_model_dir=args.paired_model_dir,
                                     hybrid_model_dir=args.hybrid_model_dir, hybrid_adapter_dir=args.hybrid_adapter_dir,
                                     hybrid_telemetry_freeze=args.hybrid_telemetry_freeze, cpu_telemetry=cpu_telemetry,
                                     network_telemetry=args.network_telemetry, experimental_llama=args.experimental_llama)
        if args.demo:
            try:
                result = load_demo_runs(service)
            except (ValueError, FileNotFoundError) as error:
                parser.exit(1, f"Demo: {error}\n")
            print("Measured UCI Rice training example:" if cpu_telemetry else "Measured XOR training example:",
                  result["category"] or result["status"], flush=True)
            if args.once:
                return
        server = stack.enter_context(PilotHTTPServer((args.host, args.port), partial(Handler, service=service, api_token=token)))
        print(f"ModelDoctor: http://{args.host}:{server.server_port}", flush=True)
        print(f"Sparade körningar: {database}. Insamling startar ingen modellinferens. Ctrl+C avslutar servern.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
