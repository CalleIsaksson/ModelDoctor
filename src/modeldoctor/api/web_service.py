"""Versioned website API using the exact training input transformation."""

import io
import csv
import hashlib
import json
from pathlib import Path
import threading

from src.modeldoctor.telemetry.fault_data import CURVES, DYNAMIC_FEATURES, FAULT_LABELS, input_hash, log_to_input, parse_number, read_log
from src.modeldoctor.diagnostics.inspection import inspect_report
from src.modeldoctor.storage.run_store import RunStore
from sdk.modeldoctor_client.model_context import MODEL_CONTEXT


PROJECT_DIR = Path(__file__).resolve().parents[3]
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_EPOCHS = 10000


def _cpu_telemetry_input_issue(target, reference, target_config, reference_config):
    if not _same_telemetry_settings(target_config, reference_config):
        return "different_configuration"
    if target["num_epochs"] != reference["num_epochs"]:
        return "different_epoch_counts"
    if any(sum(value is not None for value in json.loads(run[key])) < 2
           for run in (target, reference) for key in CURVES):
        return "insufficient_curve_points"
    return None


def _same_telemetry_settings(target, reference, *, allow_loss_investigation=True):
    metadata = {"seed", "modeldoctor_investigate"}
    a = {key: value for key, value in reference.items() if key not in metadata}
    b = {key: value for key, value in target.items() if key not in metadata}
    if allow_loss_investigation and target.get("modeldoctor_investigate") == "loss" and all(
        isinstance(config.get("loss"), str) and config["loss"].strip() for config in (a, b)
    ):
        del a["loss"]
        del b["loss"]
    return a == b


def _step_follow_up(label, target, reference):
    if label == "optimization_fault" and target["probe_update_fraction"] == 0:
        return "missing_gradients" if target["probe_grad_fraction"] == 0 else "gradients_without_updates"
    if label == "weight_fault" and target["probe_initial_std"] == 0 < reference["probe_initial_std"]:
        return "constant_initialization"
    return None


def _schedule_issue(target_log, ref_log):
    if [parse_number(row["epoch"]) for row in target_log] != [parse_number(row["epoch"]) for row in ref_log]:
        return "epoch_mismatch"
    for a, b in zip(ref_log, target_log, strict=True):
        ref_rate, target_rate = parse_number(a["adjusted_lr"]), parse_number(b["adjusted_lr"])
        if ref_rate is not None and target_rate is not None and ref_rate != target_rate:
            return "learning_rate_mismatch"
    return None


def _paired_uncertain(reference_id, target_id, mode, reason, **details):
    return {"api_version": 1, "reference_run_id": reference_id, "target_run_id": target_id,
            "status": "uncertain", "category": None, "source": None, "mode": mode,
            "explanation": None, "uncertainty_reason": reason, **details}


def _read_upload(csv_text, architecture):
    if not isinstance(csv_text, str) or len(csv_text.encode("utf-8")) > MAX_UPLOAD_BYTES:
        raise ValueError("CSV-filen får vara högst 5 MB.")
    if architecture not in {"FNN", "CNN", "RNN", "unknown"}:
        raise ValueError("Välj en giltig arkitektur.")
    reader = csv.reader(io.StringIO(csv_text.lstrip("\ufeff")))
    headers = next(reader, [])
    if len(headers) != len(set(headers)) or any(len(row) != len(headers) for row in reader if row):
        raise ValueError("CSV-filen har dubbla kolumnnamn eller fel antal kolumner på en rad.")
    if not {"epoch", *CURVES, *DYNAMIC_FEATURES}.issubset(headers):
        from sdk.modeldoctor_client import normalize_csv
        csv_text = normalize_csv(csv_text)
    log = read_log(io.StringIO(csv_text.lstrip("\ufeff")))
    if len(log) > MAX_EPOCHS:
        raise ValueError("CSV-filen får innehålla högst 10 000 epoker.")
    observed = log_to_input(log, architecture)
    return log, observed, csv_text


def prepare_upload(csv_text, architecture):
    log, observed, _ = _read_upload(csv_text, architecture)
    return log, observed


def numerical_issues(log):
    """First occurrence per signal. Keep raw tokens in CSV and JSON-safe values in reports."""
    from sdk.modeldoctor_client import SIGNALS, PROBE_COLUMNS, RESET_COLUMNS

    issues, last = {}, {}
    for row in log:
        epoch = int(float(row["epoch"]))
        for key in (*CURVES, *SIGNALS, *PROBE_COLUMNS, *RESET_COLUMNS):
            raw = row.get(key, "").strip().lower()
            if not raw or key in issues:
                continue
            if raw.startswith("tf.tensor("):
                raw = raw[10:].split(",", 1)[0].strip()
            if not raw:
                continue
            if parse_number(raw) is None:
                issues[key] = {"signal": key, "first_epoch": epoch, "value": str(float(raw)),
                               "last_finite": last.get(key), "previous_grad_norm": last.get("grad_norm"),
                               "grad_norm": parse_number(row.get("grad_norm", ""))}
            elif key != "grad_norm":
                last[key] = parse_number(raw)
        norm = parse_number(row.get("grad_norm", ""))
        if norm is not None:
            last["grad_norm"] = norm
    return list(issues.values())


def report_for_log(log, observed):
    epochs = [int(float(row["epoch"])) for row in log]
    curves = {column: [parse_number(row[column]) for row in log] for column in CURVES}
    missing = sum(parse_number(row[column]) is None for row in log for column in (*CURVES, *DYNAMIC_FEATURES))
    total = len(log) * (len(CURVES) + len(DYNAMIC_FEATURES))
    result = {"api_version": 1, "architecture": observed["architecture"], "epochs": epochs,
            "curves": curves, "num_epochs": len(log),
            "signals": {column: [parse_number(row[column]) for row in log]
                        for column in ("mean_gradient", "gradient_max", "adjusted_lr",
                                       "dying_relu", "gradient_vanish")},
            "data_quality": {"missing_values": missing, "total_values": total,
                             "missing_rate": missing / total},
            "final": {column: values[-1] for column, values in curves.items()},
            "diagnosis": None, "mode": "preview", "model": None,
            "warnings": ["Källans train_acc/val_acc kan vara ett regressionsmått och visas som registrerade värden."]}
    issues = numerical_issues(log)
    if issues:
        result.update(numerical_issues=issues, model_skip_reason="non_finite_measurement",
                      mode="critical", recommended_checks=["learning_rate", "exploding_gradients", "mixed_precision_overflow"])
    result["inspection"] = inspect_report(result)
    return result


class ModelDoctorService:
    def __init__(self, adapter_dir=None, cpu=False, quantize=True, run_store=None, inference_enabled=True,
                 paired_model_dir=None, hybrid_model_dir=None, hybrid_adapter_dir=None, hybrid_telemetry_freeze=None,
                 cpu_telemetry=False, network_telemetry=False, experimental_llama=False):
        self.single_model_requested = adapter_dir is not None
        self.adapter_dir = Path(adapter_dir or PROJECT_DIR / "models" / "modeldoctor_deep4ge")
        self.cpu, self.quantize = cpu, quantize
        self.lock = threading.Lock()
        self.loaded = None
        self.run_store = run_store
        self.inference_enabled = inference_enabled
        self.loaded_fingerprint = None
        self.paired_model_dir = Path(paired_model_dir or PROJECT_DIR / "models/modeldoctor_paired_v2")
        self.paired_loaded = None
        self.paired_loaded_fingerprint = None
        self.hybrid_model_dir = Path(hybrid_model_dir) if hybrid_model_dir is not None else None
        self.hybrid_adapter_dir = Path(hybrid_adapter_dir or PROJECT_DIR / "models/modeldoctor_overnight_v5")
        self.hybrid_loaded = None
        self.experimental_llama = experimental_llama
        self.hybrid_telemetry_freeze = Path(hybrid_telemetry_freeze) if hybrid_telemetry_freeze is not None else None
        self.hybrid_telemetry_loaded = None
        self.cpu_telemetry = cpu_telemetry
        self.cpu_telemetry_loaded = None
        self.paired_diagnosis_loaded = None
        self.model_change_loaded = None
        self.step_diagnostics_loaded = None
        self.gradient_reset_loaded = None
        self.network_diagnostics_loaded = None
        self.network_telemetry = network_telemetry

    def status(self):
        settings_path = self.adapter_dir / "modeldoctor_config.json"
        weights_exist = any((self.adapter_dir / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin"))
        available = False
        if self.single_model_requested and settings_path.is_file() and weights_exist and self.inference_enabled:
            try:
                settings = json.loads(settings_path.read_text(encoding="utf-8"))
                available = settings.get("task") == "deep4ge_fault_category" and settings.get("labels") == list(FAULT_LABELS)
            except (ValueError, OSError):
                pass
        paired_mode = "hybrid" if self.hybrid_model_dir is not None else "cpu_telemetry" if self.cpu_telemetry else "catboost"
        return {"api_version": 1, "available": available,
                "paired_available": bool(self.run_store and self.paired_model_available()),
                "paired_mode": paired_mode,
                "experimental_llama": self.experimental_llama,
                "mode": "llama" if available else "preview",
                "model": "ModelDoctor · Llama" if available else None, "max_upload_bytes": MAX_UPLOAD_BYTES,
                "required_columns": ["epoch", *CURVES, *DYNAMIC_FEATURES],
                "history_enabled": self.run_store is not None, "inference_enabled": self.inference_enabled,
                "product_version": "0.2.0"}

    def paired_model_available(self):
        if self.hybrid_model_dir is not None:
            files = [self.hybrid_model_dir / "policy.json", self.hybrid_model_dir / "hyperparameter.cbm"]
            if self.experimental_llama:
                files.extend(self.hybrid_adapter_dir / name for name in
                             ("modeldoctor_config.json", "adapter_model.safetensors"))
        elif self.cpu_telemetry:
            from src.modeldoctor.inference.cpu_telemetry import MODEL
            files = [MODEL]
        else:
            files = [self.paired_model_dir / name for name in ("modeldoctor_config.json", "triage_policy.json", "model.cbm")]
        return self.inference_enabled and all(path.is_file() for path in files)

    def ingest(self, payload):
        if self.run_store is None:
            raise ValueError("Körningshistoriken är inte aktiverad.")
        self.run_store.validate_metadata(payload)
        log, observed, normalized = _read_upload(payload.get("csv"), payload.get("architecture", "unknown"))
        result = report_for_log(log, observed)
        result["collection_status"] = payload.get("status", "completed")
        # Collection never triggers GPU inference, even at the end of a run.
        payload = {**payload, "csv": normalized.replace("\r\n", "\n").rstrip("\n") + "\n"}
        return self.run_store.upsert(payload, result)

    def analyze_run(self, run_id):
        run = self.run_store.get(run_id)
        if run["status"] != "completed":
            raise ValueError("Modellanalys kräver en avslutad körning. Kurvor och kontroller fungerar under träningen.")
        result = self.analyze(run["csv"], run["architecture"])
        return self.run_store.save_analysis(run_id, run["revision"], result)

    def analyze_paired(self, reference_id, target_id, trusted_reference):
        """Compare two completed runs only after the user chooses a known reference."""
        if self.run_store is None or not self.status()["paired_available"]:
            raise ValueError("Den lokala referensmodellen är inte tillgänglig.")
        if trusted_reference is not True:
            raise ValueError("Bekräfta att A är en känd referenskörning för samma program.")
        if not isinstance(reference_id, str) or not isinstance(target_id, str) or not reference_id or reference_id == target_id:
            raise ValueError("Välj två olika sparade körningar.")
        reference, target = self.run_store.get(reference_id), self.run_store.get(target_id)
        return self._compare_runs(reference, target, reference_id, target_id)

    def analyze_upload_pair(self, payload):
        """Analyze a single request's CSVs without adding them to run history."""
        if not isinstance(payload, dict) or payload.get("api_version", 1) != 1:
            raise ValueError("API-versionen stöds inte. Använd version 1.")
        if (self.hybrid_model_dir is None and not self.cpu_telemetry) or not self.paired_model_available():
            raise ValueError("Jämförelsemodellen är inte tillgänglig.")
        if payload.get("trusted_reference") is not True:
            raise ValueError("Bekräfta att A är en känd referenskörning för samma program och dataset.")
        if payload.get("architecture") not in ("FNN", "CNN", "RNN"):
            raise ValueError("Ange en arkitektur för båda körningarna.")
        common = {"project": "uploaded comparison", "dataset": "same split confirmed",
                  "architecture": payload.get("architecture"), "metric_name": payload.get("metric_name")}
        runs = []
        for side in ("reference", "target"):
            upload = payload.get(side)
            if not isinstance(upload, dict) or not isinstance(upload.get("csv"), str):
                raise ValueError("Ladda upp en CSV-fil för vardera körningen.")
            _, _, metadata = RunStore.validate_metadata({**common, "run_id": side, "config": upload.get("config", {})})
            runs.append({**metadata, "csv": upload["csv"]})
        return self._compare_runs(*runs, "reference", "target")

    def _compare_runs(self, reference, target, reference_id, target_id):
        if reference["status"] != "completed" or target["status"] != "completed":
            raise ValueError("Båda körningarna måste vara avslutade.")
        for key, title in (("project", "projekt"), ("dataset", "dataset"), ("architecture", "arkitektur"), ("metric_name", "mått")):
            a, b = reference.get(key), target.get(key)
            if not a or a in {"unspecified", "unknown"} or a != b:
                raise ValueError(f"Körningarna behöver samma angivna {title}.")
        if target["architecture"] not in {"FNN", "CNN", "RNN"}:
            raise ValueError("Ange en arkitektur för båda körningarna.")
        ref_log, ref_input = prepare_upload(reference["csv"], reference["architecture"])
        target_log, target_input = prepare_upload(target["csv"], target["architecture"])
        issues = {side: found for side, log in (("reference", ref_log), ("target", target_log))
                  if (found := numerical_issues(log))}
        if issues:
            return {"api_version": 1, "reference_run_id": reference_id, "target_run_id": target_id,
                    "status": "critical", "mode": "measured", "category": None, "source": "telemetry",
                    "uncertainty_reason": "non_finite_measurement", "numerical_issues_by_run": issues,
                    "explanation": None}
        target_config, ref_config = dict(target.get("config", {})), dict(reference.get("config", {}))
        target_context, ref_context = target_config.pop(MODEL_CONTEXT, None), ref_config.pop(MODEL_CONTEXT, None)
        missing_by_run = {}
        for side, log in (("reference", ref_log), ("target", target_log)):
            if any(sum(parse_number(row[column]) is not None for row in log) < 2 for column in ("train_loss", "val_loss")):
                raise ValueError("Båda körningarna behöver minst två uppmätta train_loss- och val_loss-värden.")
            missing_by_run[side] = sorted(
                key for key in DYNAMIC_FEATURES if key != "adjusted_lr"
                and not any(parse_number(row[key]) is not None for row in log)
            )
        missing_signals = sorted(set(missing_by_run["reference"]) | set(missing_by_run["target"]))
        step_enabled = self.cpu_telemetry or self.hybrid_telemetry_freeze is not None
        step_check = {"status": "different_configuration"} if step_enabled else None
        if (step_enabled or self.network_telemetry) and _same_telemetry_settings(
                target_config, ref_config, allow_loss_investigation=False):
            suggestion = None
            source = "step_probe"
            if step_enabled:
                step_check, suggestion = self._diagnose_steps(target_log, ref_log)
                if step_check["status"] == "invalid_reference":
                    mode = "hybrid" if self.hybrid_model_dir is not None else "cpu_telemetry"
                    return _paired_uncertain(reference_id, target_id, mode, "invalid_reference",
                                             optimizer_check=step_check)
            if suggestion is None and step_enabled:
                suggestion = self._diagnose_gradient_reset(target_log, ref_log)
                source = "gradient_reset"
            if suggestion is None and self.network_telemetry and target_context is not None and ref_context is not None:
                suggestion = self._diagnose_network(target_log, ref_log, target_input, ref_input, target_context, ref_context)
                source = "network"
            if suggestion is not None:
                label, explanation = suggestion
                return {"api_version": 1, "reference_run_id": reference_id, "target_run_id": target_id,
                        "status": "suggestion", "category": label, "source": source,
                        "mode": "hybrid" if self.hybrid_model_dir is not None else "cpu_telemetry",
                        "explanation": explanation, "optimizer_check": step_check}
        telemetry_mode = "hybrid" if self.hybrid_model_dir is not None else "cpu_telemetry" if self.cpu_telemetry else None
        step_status = step_check["status"] if step_check else None
        optimizer_reason = {
            "insufficient_overlap": "optimizer_insufficient_overlap",
            "epoch_mismatch": "optimizer_epoch_mismatch",
            "learning_rate_mismatch": "optimizer_learning_rate_mismatch",
            "no_deviation_detected": "optimizer_no_deviation_detected",
        }.get(step_status)
        if input_hash(ref_input) == input_hash(target_input):
            if telemetry_mode:
                return _paired_uncertain(reference_id, target_id, telemetry_mode,
                                         optimizer_reason or "identical_observations", optimizer_check=step_check)
            raise ValueError("Referensen och körningen måste innehålla olika mätningar.")
        if missing_signals:
            sparse_intervention = False
            if self.hybrid_model_dir is not None:
                from src.modeldoctor.inference.hybrid_inference import intervention_features
                sparse_intervention = intervention_features(target_input, ref_input, target_config, ref_config) is not None
            if not sparse_intervention:
                if telemetry_mode:
                    return _paired_uncertain(reference_id, target_id, telemetry_mode,
                                             optimizer_reason or "missing_training_signals", optimizer_check=step_check,
                                             missing_signals=missing_signals, missing_signals_by_run=missing_by_run)
                raise ValueError("Båda körningarna behöver 22 uppmätta interna träningssignaler. "
                                 "Saknas i minst en körning: " + ", ".join(missing_signals) + ".")
        instrumented_mode = (self.cpu_telemetry if self.hybrid_model_dir is None else
                             self.hybrid_telemetry_freeze is not None and not (target_config or ref_config))
        if (instrumented_mode and not missing_signals
                and _cpu_telemetry_input_issue(target_input, ref_input, target_config, ref_config) is None):
            decision = self._diagnose_instrumented(target_log, ref_log, target_input, ref_input,
                                                   target_context, ref_context)
            if decision is not None:
                label, source, explanation = decision
                if label is None:
                    return _paired_uncertain(reference_id, target_id, telemetry_mode, "uncertain_model",
                                             optimizer_check=step_check)
                return {"api_version": 1, "reference_run_id": reference_id, "target_run_id": target_id,
                        "status": "suggestion", "category": label, "source": source, "mode": telemetry_mode,
                        "explanation": explanation, "uncertainty_reason": None, "optimizer_check": step_check}
        if self.hybrid_model_dir is not None:
            from src.modeldoctor.inference.hybrid_inference import HybridModel
            with self.lock:
                if self.hybrid_loaded is None:
                    self.hybrid_loaded = HybridModel(self.hybrid_model_dir, self.hybrid_adapter_dir,
                                                     cpu=self.cpu, quantize=self.quantize,
                                                     enable_llama=self.experimental_llama)
                label, source = self.hybrid_loaded.predict(target_input, ref_input, target_config, ref_config,
                                                           intervention_only=bool(missing_signals))
                if label is None and self.experimental_llama and self.hybrid_telemetry_freeze is not None and not (
                        target_config or ref_config or missing_signals):
                    from src.modeldoctor.inference.paired_telemetry_inference import PairedTelemetryModel
                    if self.hybrid_telemetry_loaded is None:
                        self.hybrid_telemetry_loaded = PairedTelemetryModel(self.hybrid_telemetry_freeze,
                                                                          cpu=self.cpu, quantize=self.quantize)
                    label = self.hybrid_telemetry_loaded.predict(target_input, ref_input)
                    source = "llama" if label is not None else None
            return {"api_version": 1, "reference_run_id": reference_id, "target_run_id": target_id,
                    "status": "suggestion" if label is not None else "uncertain", "category": label,
                    "source": source, "mode": "hybrid", "optimizer_check": step_check,
                    "note": "Experimentellt modellförslag. En utebliven diagnos bekräftar inte felfri träning."}
        if self.cpu_telemetry:
            from src.modeldoctor.inference.cpu_telemetry import CpuTelemetryModel
            from src.modeldoctor.inference.cpu_telemetry_explanation import explain_suggestion

            label = None
            explanation = None
            reason = _cpu_telemetry_input_issue(target_input, ref_input, target_config, ref_config)
            if reason is None:
                with self.lock:
                    if self.cpu_telemetry_loaded is None:
                        self.cpu_telemetry_loaded = CpuTelemetryModel()
                    model = self.cpu_telemetry_loaded
                    label = model.predict(target_input, ref_input)
                    if label is not None:
                        explanation = explain_suggestion(model, target_input, ref_input, label)
                    else:
                        reason = "uncertain_model"
            return {"api_version": 1, "reference_run_id": reference_id, "target_run_id": target_id,
                    "status": "suggestion" if label is not None else "uncertain", "category": label,
                    "source": "cpu_telemetry" if label is not None else None, "mode": "cpu_telemetry",
                    "explanation": explanation, "uncertainty_reason": reason, "optimizer_check": step_check}
        from src.modeldoctor.inference.paired_inference import load_paired_model, paired_files, predict_paired
        fingerprint = tuple((path.name, path.stat().st_mtime_ns, path.stat().st_size) for path in paired_files(self.paired_model_dir))
        with self.lock:
            if self.paired_loaded is None or fingerprint != self.paired_loaded_fingerprint:
                try:
                    self.paired_loaded = load_paired_model(self.paired_model_dir)
                except RuntimeError as error:
                    raise ValueError(str(error)) from error
                self.paired_loaded_fingerprint = fingerprint
            model, config, policy = self.paired_loaded
            result = predict_paired(model, config, policy, target_input, ref_input)
        return {"api_version": 1, "reference_run_id": reference_id, "target_run_id": target_id,
                **result, "model_sha256": config["model_sha256"],
                "note": "Experimentellt förslag utifrån en användarvald referens; inte en fastställd grundorsak."}

    def _diagnose_instrumented(self, target_log, ref_log, target, reference, target_context, ref_context):
        from src.modeldoctor.diagnostics.step_diagnostics import paired_probes, reference_issues

        probe, reference_probe, _ = paired_probes(target_log, ref_log)
        if probe is None or reference_probe is None or reference_issues(reference_probe) or _schedule_issue(target_log, ref_log) is not None:
            return None
        from src.modeldoctor.diagnostics.paired_diagnosis_v2 import MODEL_PATH, PairedDiagnosisModel
        from src.modeldoctor.diagnostics.network_diagnostics import LABELS as CHANGE_LABELS, context_category, observations

        if not MODEL_PATH.is_file():
            return None
        with self.lock:
            if self.paired_diagnosis_loaded is None:
                self.paired_diagnosis_loaded = PairedDiagnosisModel()
            label = self.paired_diagnosis_loaded.predict({
                **target, "trusted_reference": reference, "probe": probe, "reference_probe": reference_probe,
                "model_context": target_context, "reference_context": ref_context,
            })
            if label is not None:
                context = (observations(target, reference, target_context, ref_context)
                           if label in CHANGE_LABELS else None)
                return label, "paired_diagnosis", context[2] if context is not None and context[0] == label else None
            if context_category(target_context, ref_context) == "layer_fault":
                from src.modeldoctor.diagnostics.model_change_diagnostics import MODEL_PATH as CHANGE_MODEL_PATH, ModelChangeDiagnostic

                if CHANGE_MODEL_PATH.is_file():
                    if self.model_change_loaded is None:
                        self.model_change_loaded = ModelChangeDiagnostic()
                    result = self.model_change_loaded.predict(target, reference, target_context, ref_context)
                    if result is not None:
                        return result[0], "model_change", result[1]
        return None, None, None

    def _diagnose_steps(self, target_log, ref_log):
        from src.modeldoctor.diagnostics.step_diagnostics import MODEL_PATH, StepDiagnosticModel, explain_steps, paired_probes, reference_issues

        target, reference, issue = paired_probes(target_log, ref_log)
        if issue:
            return issue, None
        if reasons := reference_issues(reference):
            return {"status": "invalid_reference", "zero_signals": reasons}, None
        if not MODEL_PATH.is_file():
            return {"status": "unavailable"}, None
        issue = _schedule_issue(target_log, ref_log)
        if issue:
            return {"status": issue}, None
        with self.lock:
            if self.step_diagnostics_loaded is None:
                self.step_diagnostics_loaded = StepDiagnosticModel()
            label = self.step_diagnostics_loaded.predict(target, reference)
        if label is None:
            return {"status": "no_deviation_detected"}, None
        explanation = explain_steps(target, reference)
        explanation["step_follow_up"] = _step_follow_up(label, target, reference)
        return {"status": "suggestion"}, (label, explanation)

    def _diagnose_network(self, target_log, ref_log, target, reference, target_context, ref_context):
        from src.modeldoctor.diagnostics.network_policy import POLICY_PATH, ValidatedNetworkModel

        if not POLICY_PATH.is_file() or _schedule_issue(target_log, ref_log) is not None:
            return None
        with self.lock:
            if self.network_diagnostics_loaded is None:
                self.network_diagnostics_loaded = ValidatedNetworkModel()
            return self.network_diagnostics_loaded.predict(target, reference, target_context, ref_context)

    def _diagnose_gradient_reset(self, target_log, ref_log):
        from src.modeldoctor.diagnostics.gradient_reset_diagnostics import (
            MODEL_PATH, GradientResetModel, compare_reset_measurements, explain_gradient_reset,
        )

        observed = compare_reset_measurements(target_log, ref_log)
        if observed is None or not MODEL_PATH.is_file() or _schedule_issue(target_log, ref_log) is not None:
            return None
        with self.lock:
            if self.gradient_reset_loaded is None:
                self.gradient_reset_loaded = GradientResetModel(MODEL_PATH)
            if not self.gradient_reset_loaded.predict(*observed.rates):
                return None
        return "optimization_fault", explain_gradient_reset(observed, target_log)

    def adapter_fingerprint(self):
        names = ("modeldoctor_config.json", "adapter_model.safetensors", "adapter_model.bin")
        return tuple((name, path.stat().st_mtime_ns, path.stat().st_size)
                     for name in names if (path := self.adapter_dir / name).is_file())

    def provenance(self):
        manifest = {}
        for name, _, _ in self.adapter_fingerprint():
            digest = hashlib.sha256()
            with (self.adapter_dir / name).open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            manifest[name] = digest.hexdigest()
        return {"adapter_files_sha256": manifest, "task": "deep4ge_fault_category",
                "product_version": "0.2.0", "scope": "Experimental classification of Deep4ge mutation categories"}

    def analyze(self, csv_text, architecture):
        log, observed = prepare_upload(csv_text, architecture)
        result = report_for_log(log, observed)
        if result.get("numerical_issues") or not self.status()["available"]:
            return result
        if not any(parse_number(row[key]) is not None for row in log for key in DYNAMIC_FEATURES if key != "adjusted_lr"):
            result["model_skip_reason"] = "insufficient_training_signals"
            result["warnings"].append("Enbart kurvor och learning rate räcker inte som underlag för den tränade felklassificeraren. Träningssignaler saknas.")
            return result
        from src.modeldoctor.inference.fault_prompts import extract_diagnosis
        from src.modeldoctor.inference.adapter_inference import load_saved_adapter, predict_rows
        import torch
        with self.lock:
            fingerprint = self.adapter_fingerprint()
            if self.loaded is None or fingerprint != self.loaded_fingerprint:
                self.loaded = load_saved_adapter(self.adapter_dir, self.cpu or not torch.cuda.is_available(), self.quantize)
                self.loaded_fingerprint = fingerprint
                self.loaded_provenance = self.provenance()
            model, tokenizer, settings = self.loaded
            if settings["curve_points"] != 12:
                observed = log_to_input(log, architecture, settings["curve_points"])
            answer = predict_rows(model, tokenizer, [observed], settings["max_length"])[0]
            provenance = self.loaded_provenance
        category = extract_diagnosis(answer)
        if category == "unparsed":
            raise ValueError("Modellen kunde inte ge en giltig kategori. Prova igen eller kontrollera loggen.")
        result.update(diagnosis=category, mode="llama", model="ModelDoctor · Llama")
        result["model_provenance"] = provenance
        return result
