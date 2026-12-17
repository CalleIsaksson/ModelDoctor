import csv
from functools import partial
import http.client
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.modeldoctor.telemetry.fault_data import FAULT_LABELS, CURVES, DYNAMIC_FEATURES, INPUT_COLUMNS, log_to_input, read_log
from src.modeldoctor.api.web_server import Handler, load_demo_runs
from src.modeldoctor.api.web_service import ModelDoctorService, prepare_upload
from research.experiments.build_paired_policy import make_policy


ROOT = Path(__file__).resolve().parents[1]
CSV = (ROOT / "web" / "dist" / "examples" / "rnn_training_log.csv").read_text(encoding="utf-8")


class WebServiceTests(unittest.TestCase):
    def test_non_finite_loss_survives_sdk_and_preempts_model(self):
        from sdk.modeldoctor_client import Run, normalize_csv
        with tempfile.TemporaryDirectory() as directory, patch("sdk.modeldoctor_client.post_snapshot"):
            service, runs = self.paired_fixture(directory)
            for value in ("nan", "inf", "-inf"):
                with Run("collapse", data_dir=directory) as run:
                    run.log(12, train_loss=.4281, signals={"grad_norm": 2.31})
                    run.log(13)
                    run.log(14, train_loss=float(value), signals={"grad_norm": 1847.62})
                text = json.loads((Path(directory) / f"{run.run_id}.json").read_text())["csv"]
                result = service.analyze(text, "RNN")
                json.dumps(result, allow_nan=False)
                self.assertEqual(result["numerical_issues"], [{"first_epoch": 14, "value": value,
                    "last_finite": .4281, "signal": "train_loss", "grad_norm": 1847.62, "previous_grad_norm": 2.31}])
                runs["target"]["csv"] = text
                pair = service.analyze_paired("reference", "target", True)
                self.assertEqual(pair["status"], "critical")
                self.assertEqual(pair["numerical_issues_by_run"]["target"], result["numerical_issues"])
            self.assertNotIn("numerical_issues", service.analyze(normalize_csv("epoch,train_loss\n1,\n"), "RNN"))

    def test_logged_activation_and_learning_rate_evidence_survives_api_conversion(self):
        reader = csv.DictReader(io.StringIO(CSV))
        rows = list(reader)
        self.assertGreaterEqual(len(rows), 3)
        for row in rows[-3:]:
            row.update(dying_relu='1', gradient_vanish='1', adjusted_lr='0')
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=reader.fieldnames)
        writer.writeheader(); writer.writerows(rows)
        result = ModelDoctorService(inference_enabled=False).analyze(stream.getvalue(), 'RNN')
        findings = {item['id']: item for item in result['inspection']['findings']}
        self.assertIn('logged_dying_relu', findings)
        self.assertIn('logged_gradient_vanish', findings)
        self.assertIn('logged_zero_lr', findings)
        self.assertIsNone(result['diagnosis'])
        self.assertFalse(findings['logged_dying_relu']['evidence']['definition_verified'])

    def test_legacy_single_log_model_requires_explicit_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter = root / "models/modeldoctor_deep4ge"
            adapter.mkdir(parents=True)
            (adapter / "modeldoctor_config.json").write_text(json.dumps({"task": "deep4ge_fault_category", "labels": list(FAULT_LABELS)}), encoding="utf-8")
            (adapter / "adapter_model.safetensors").write_bytes(b"fixture")
            with patch("src.modeldoctor.api.web_service.PROJECT_DIR", root):
                self.assertFalse(ModelDoctorService().status()["available"])
                self.assertTrue(ModelDoctorService(adapter).status()["available"])

    def test_policy_never_certifies_healthy_and_excludes_unsupported_categories(self):
        def metric(accepted, correct, programs):
            return {"accepted": accepted, "correct": correct, "programs": programs,
                    "precision": correct / accepted if accepted else None}
        report = {"model": {"model_sha256": "fixture"}, "validation": {"examples": 100},
                  "thresholds": {"no_injected_fault": 0.5, "loss_fault": 0.9, "activation_fault": 0.8},
                  "validation_triage": {"per_label": {"no_injected_fault": metric(40, 40, 3),
                      "loss_fault": metric(25, 23, 3), "activation_fault": metric(0, 0, 0)}}}
        policy = make_policy(report, "fixture")
        self.assertEqual(set(policy["categories"]), {"loss_fault"})
        self.assertEqual(policy["validation_coverage"], 0.25)
        self.assertEqual(policy["validation_accuracy_among_accepted"], 23 / 25)
        self.assertFalse(policy["independent_final_test_evaluated"])

    def paired_fixture(self, directory):
        model_dir = Path(directory) / "paired"
        model_dir.mkdir()
        for name in ("modeldoctor_config.json", "triage_policy.json", "model.cbm"):
            (model_dir / name).write_bytes(b"fixture")
        reader = csv.DictReader(io.StringIO(CSV))
        rows = list(reader)
        rows[-1]["train_loss"] = str(float(rows[-1]["train_loss"]) + 0.01)
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        common = {"status": "completed", "project": "project-1", "dataset": "v1",
                  "architecture": "RNN", "metric_name": "accuracy"}
        runs = {"reference": {**common, "csv": CSV}, "target": {**common, "csv": output.getvalue()}}
        store = SimpleNamespace(get=lambda run_id: runs[run_id])
        return ModelDoctorService(Path(directory) / "missing_adapter", run_store=store, paired_model_dir=model_dir), runs

    def test_paired_analysis_requires_an_explicit_compatible_reference_and_caches(self):
        with tempfile.TemporaryDirectory() as directory:
            service, runs = self.paired_fixture(directory)
            self.assertTrue(service.status()["paired_available"])
            with patch("src.modeldoctor.inference.paired_inference.load_paired_model", return_value=("model", {"model_sha256": "fixture"}, {})) as load, \
                 patch("src.modeldoctor.inference.paired_inference.predict_paired", return_value={"status": "suggestion", "category": "loss_fault"}) as predict:
                with self.assertRaisesRegex(ValueError, "Bekräfta"):
                    service.analyze_paired("reference", "target", False)
                with self.assertRaisesRegex(ValueError, "två olika"):
                    service.analyze_paired("reference", "reference", True)
                runs["target"]["dataset"] = "different"
                with self.assertRaisesRegex(ValueError, "dataset"):
                    service.analyze_paired("reference", "target", True)
                runs["target"]["dataset"] = "v1"
                result = service.analyze_paired("reference", "target", True)
                service.analyze_paired("reference", "target", True)
                self.assertEqual(result["status"], "suggestion")
                self.assertEqual(result["category"], "loss_fault")
                self.assertEqual(set(predict.call_args.args[3]), set(INPUT_COLUMNS))
                self.assertEqual(set(predict.call_args.args[4]), set(INPUT_COLUMNS))
                load.assert_called_once()

    def test_cpu_telemetry_demo_uses_portable_artifact_and_compares_saved_runs(self):
        from src.modeldoctor.storage.run_store import RunStore

        with tempfile.TemporaryDirectory() as directory:
            service = ModelDoctorService(run_store=RunStore(Path(directory) / "runs.db"), cpu_telemetry=True)
            self.assertEqual(service.status()["paired_mode"], "cpu_telemetry")
            result = load_demo_runs(service)
            self.assertEqual((result["status"], result["category"], result["source"]),
                             ("suggestion", "loss_fault", "cpu_telemetry"))
            self.assertIsNone(result["uncertainty_reason"])
            model = service.cpu_telemetry_loaded
            attribution = result["explanation"]
            self.assertEqual(attribution["alternative_category"], "no_injected_fault")
            self.assertEqual([row["signal"] for row in attribution["signals"]],
                             ["mean_grad_mean", "mean_gradient_last", "std_activation_mean"])
            self.assertAlmostEqual(attribution["signals"][0]["reference"], 0.00017902)
            self.assertAlmostEqual(attribution["signals"][0]["target"], -0.017616)
            curves_only = service.analyze_paired("reference", "curves-only", True)
            self.assertEqual((curves_only["status"], curves_only["category"], curves_only["uncertainty_reason"]),
                             ("uncertain", None, "missing_training_signals"))
            stored_target = service.run_store.get("target")
            stored_curves = service.run_store.get("curves-only")
            self.assertEqual(service.run_store.get("reference")["config"]["loss"], "cross_entropy")
            self.assertEqual(stored_target["config"]["loss"], "l1_on_logits")
            self.assertEqual(stored_curves["report"]["curves"], stored_target["report"]["curves"])
            self.assertFalse(curves_only["missing_signals_by_run"]["reference"])
            self.assertTrue(curves_only["missing_signals_by_run"]["target"])
            altered = service.run_store.get("target")
            altered.update(run_id="different-config", config={"learning_rate": 0.02})
            service.ingest(altered)
            uncertain = service.analyze_paired("reference", "different-config", True)
            self.assertEqual(uncertain["status"], "uncertain")
            self.assertEqual(uncertain["uncertainty_reason"], "different_configuration")
            self.assertIsNone(uncertain["explanation"])
            self.assertIs(service.cpu_telemetry_loaded, model)

    def test_cpu_telemetry_disambiguates_ineligible_runs_from_model_uncertainty(self):
        from src.modeldoctor.storage.run_store import RunStore

        with tempfile.TemporaryDirectory() as directory:
            service = ModelDoctorService(run_store=RunStore(Path(directory) / "runs.db"), cpu_telemetry=True)
            load_demo_runs(service)
            target = service.run_store.get("target")
            lines = target["csv"].splitlines()
            service.ingest({**target, "run_id": "short-log", "csv": "\n".join(lines[:-1])})
            log = csv.DictReader(io.StringIO(target["csv"]))
            output = io.StringIO(newline="")
            writer = csv.DictWriter(output, fieldnames=log.fieldnames)
            writer.writeheader()
            writer.writerows({**row, "val_acc": ""} for row in log)
            service.ingest({**target, "run_id": "missing-metric", "csv": output.getvalue()})
            with patch.object(service.cpu_telemetry_loaded, "predict", return_value=None) as predict:
                for run_id, reason in (("short-log", "different_epoch_counts"),
                                       ("missing-metric", "insufficient_curve_points")):
                    result = service.analyze_paired("reference", run_id, True)
                    self.assertEqual(result["uncertainty_reason"], reason)
                    self.assertEqual(result["status"], "uncertain")
                    self.assertIsNone(result["category"])
                predict.assert_not_called()
                result = service.analyze_paired("reference", "target", True)
                self.assertEqual(result["uncertainty_reason"], "uncertain_model")
                self.assertIsNone(result["explanation"])
                predict.assert_called_once()

    def test_invalid_reference_is_not_a_healthy_comparison(self):
        from sdk.modeldoctor_client import normalize_csv
        from sdk.modeldoctor_client.step_probe import PROBE_COLUMNS
        with tempfile.TemporaryDirectory() as directory:
            service, runs = self.paired_fixture(directory)
            service.cpu_telemetry = True
            for grad, update in ((0, 0), (1, 0), (0, 1)):
                for side in runs:
                    rows = "".join(f"{i},2,2,6,{grad},{update},0,.22\n" for i in range(2))
                    runs[side]["csv"] = normalize_csv("epoch,train_loss,val_loss," + ",".join(PROBE_COLUMNS) + "\n" + rows)
                result = service.analyze_paired("reference", "target", True)
                self.assertEqual(result["uncertainty_reason"], "invalid_reference")
                self.assertEqual(result["optimizer_check"]["zero_signals"],
                                 [k for k, v in zip(PROBE_COLUMNS[1:3], (grad, update)) if not v])

    def test_probe_aggregates_only_shared_epochs(self):
        from sdk.modeldoctor_client import normalize_csv
        from sdk.modeldoctor_client.step_probe import PROBE_COLUMNS
        def log(updates):
            return normalize_csv("epoch,train_loss,val_loss," + ",".join(PROBE_COLUMNS) + "\n" +
                "".join(f"{i},2,2," + (f"6,1,{v},0,.22" if v is not None else ",,,,") + "\n"
                        for i, v in enumerate(updates)))
        with tempfile.TemporaryDirectory() as directory:
            service, runs = self.paired_fixture(directory)
            service.cpu_telemetry = True
            runs["reference"]["csv"] = log([1, 1, None, None])
            for count, values in enumerate(([None, None, 0, 0], [1, None, 0, 0])):
                runs["target"]["csv"] = log(values)
                result = service.analyze_paired("reference", "target", True)
                self.assertEqual(result["optimizer_check"], {"status": "insufficient_overlap",
                                 "shared_epochs": count, "required_epochs": 2})
                self.assertIsNone(result["category"])
            runs["target"]["csv"] = log([0, 0, 1, 1])
            result = service.analyze_paired("reference", "target", True)
            self.assertEqual(result["explanation"]["step_signals"][1]["target"], 0)

    def test_recorded_optimizer_steps_can_supply_a_diagnosis_without_legacy_signals(self):
        from sdk.modeldoctor_client import normalize_csv
        from sdk.modeldoctor_client.step_probe import PROBE_COLUMNS

        with tempfile.TemporaryDirectory() as directory:
            service, runs = self.paired_fixture(directory)
            service.cpu_telemetry = True
            header = "epoch,train_loss,val_loss,adjusted_lr," + ",".join(PROBE_COLUMNS)
            for name, measured in (("reference", "6,1,1,0,0.22"), ("target", "6,0,0,0,0.22")):
                # The older features are identical. Only the measured gradients and weights differ.
                runs[name]["csv"] = normalize_csv(f"{header}\n0,2,2,.1,{measured}\n1,2,2,.1,{measured}\n")
            result = service.analyze_paired("reference", "target", True)
            self.assertEqual((result["status"], result["category"], result["source"]),
                             ("suggestion", "optimization_fault", "step_probe"))
            self.assertEqual(result["optimizer_check"], {"status": "suggestion"})
            direct = service.analyze_upload_pair({**runs, "trusted_reference": True,
                                                  "architecture": "RNN", "metric_name": "accuracy"})
            self.assertEqual(direct["category"], "optimization_fault")
            signals = result["explanation"]["step_signals"]
            self.assertEqual([(row["reference"], row["target"]) for row in signals[:2]], [(1, 0), (1, 0)])
            self.assertEqual(result["explanation"]["step_follow_up"], "missing_gradients")
            for measured, label, follow_up in (
                ("6,1,0,0,0.22", "optimization_fault", "gradients_without_updates"),
                ("6,1,0.4,1,0", "weight_fault", "constant_initialization"),
            ):
                csv_text = normalize_csv(f"{header}\n0,2,2,.1,{measured}\n1,2,2,.1,{measured}\n")
                changed = {**runs["target"], "csv": csv_text}
                with patch.object(service.run_store, "get", side_effect=lambda run_id: changed if run_id == "target" else runs[run_id]):
                    result = service.analyze_paired("reference", "target", True)
                self.assertEqual((result["category"], result["explanation"]["step_follow_up"]), (label, follow_up))
            for name, csv, status, reason in (
                ("rate", f"0,2,2,.2,6,1,0,0,0.22\n1,2,2,.2,6,1,0,0,0.22\n",
                 "learning_rate_mismatch", "optimizer_learning_rate_mismatch"),
                ("ep_state", "".join(f"{i},2,2,.1,6,1,0,0,0.22\n" for i in range(4)),
                 "epoch_mismatch", "optimizer_epoch_mismatch"),
                ("ep_positions", "1,2,2,.1,6,1,0,0,0.22\n2,2,2,.1,6,1,0,0,0.22\n",
                 "epoch_mismatch", "optimizer_epoch_mismatch"),
                ("healthy", "0,1.9,1.9,.1,6,1,1,0,0.22\n1,1.8,1.8,.1,6,1,1,0,0.22\n",
                 "no_deviation_detected", "optimizer_no_deviation_detected"),
                ("missing", "0,1.9,1.9,.1,0,,,,\n1,1.8,1.8,.1,0,,,,\n",
                 "missing_measurements", "missing_training_signals"),
            ):
                with self.subTest(case=name):
                    runs["target"]["csv"] = normalize_csv(f"{header}\n{csv}")
                    runs["target"]["config"] = {"seed": 13} if name == "healthy" else {}
                    result = service.analyze_paired("reference", "target", True)
                    self.assertEqual((result["status"], result["category"]), ("uncertain", None))
                    self.assertEqual(result["optimizer_check"]["status"], status)
                    self.assertEqual(result["uncertainty_reason"], reason)
                    if status == "missing_measurements":
                        self.assertEqual(result["optimizer_check"]["insufficient_runs"], ["target"])

    def test_paired_analysis_rejects_identical_or_missing_signals(self):
        with tempfile.TemporaryDirectory() as directory:
            service, runs = self.paired_fixture(directory)
            runs["target"]["csv"] = CSV
            with self.assertRaisesRegex(ValueError, "olika mätningar"):
                service.analyze_paired("reference", "target", True)
            from sdk.modeldoctor_client import normalize_csv
            runs["target"]["csv"] = normalize_csv("epoch,train_loss,val_loss\n0,1,1\n1,0.5,0.6\n")
            with self.assertRaisesRegex(ValueError, "träningssignaler"):
                service.analyze_paired("reference", "target", True)
            runs["target"]["csv"] = normalize_csv(
                "epoch,train_loss,val_loss,mean_grad\n0,1,1,0.01\n1,0.5,0.6,0.02\n")
            with self.assertRaisesRegex(ValueError, "22 uppmätta interna träningssignaler") as error:
                service.analyze_paired("reference", "target", True)
            self.assertIn("dying_relu", str(error.exception))
            self.assertNotIn("mean_grad,", str(error.exception))

    def test_instrumented_pair_preserves_the_trained_models_abstention(self):
        from sdk.modeldoctor_client.step_probe import PROBE_COLUMNS

        with tempfile.TemporaryDirectory() as directory:
            service, runs = self.paired_fixture(directory)
            service.cpu_telemetry = True
            for run in runs.values():
                header, *rows = run["csv"].splitlines()
                run["csv"] = "\n".join([header + "," + ",".join(PROBE_COLUMNS),
                                         *(row + ",6,1,1,0,0.22" for row in rows)])
            with patch("src.modeldoctor.diagnostics.paired_diagnosis_v2.PairedDiagnosisModel") as load:
                predict = load.return_value.predict
                predict.side_effect = ["regularization_fault", None]
                result = service.analyze_paired("reference", "target", True)
                self.assertEqual((result["status"], result["category"], result["source"]),
                                 ("suggestion", "regularization_fault", "paired_diagnosis"))
                self.assertEqual(predict.call_args.args[0]["probe"]["probe_update_fraction"], 1.)
                result = service.analyze_paired("reference", "target", True)
                self.assertEqual((result["status"], result["category"], result["uncertainty_reason"]),
                                 ("uncertain", None, "uncertain_model"))
                self.assertIsNone(service.cpu_telemetry_loaded)
                load.assert_called_once()

    def test_measured_model_change_runs_only_after_the_comparison_model_abstains(self):
        from sdk.modeldoctor_client.model_context import MODEL_CONTEXT
        from sdk.modeldoctor_client.step_probe import PROBE_COLUMNS

        with tempfile.TemporaryDirectory() as directory:
            service, runs = self.paired_fixture(directory)
            service.cpu_telemetry = True
            context = {"parameters": 850, "parameterized_modules": 4, "dropout_max": .1, "weight_decay_max": .01}
            target_context = {**context, "parameters": 180}
            for name, run in runs.items():
                header, *rows = run["csv"].splitlines()
                run["csv"] = "\n".join([header + "," + ",".join(PROBE_COLUMNS),
                                         *(row + ",6,1,1,0,0.22" for row in rows)])
                run["config"] = {MODEL_CONTEXT: target_context if name == "target" else context}
            evidence = {"network_signals": [{"name": "Antal parametrar", "reference": 850, "target": 180, "fraction": False}]}
            artifact = Path(directory) / "model_change.json"
            artifact.write_text("fixture", encoding="utf-8")
            with patch("src.modeldoctor.diagnostics.paired_diagnosis_v2.PairedDiagnosisModel") as existing, \
                 patch("src.modeldoctor.diagnostics.model_change_diagnostics.MODEL_PATH", artifact), \
                 patch("src.modeldoctor.diagnostics.model_change_diagnostics.ModelChangeDiagnostic") as specialist:
                existing.return_value.predict.side_effect = ["loss_fault", None]
                specialist.return_value.predict.return_value = ("layer_fault", evidence)
                result = service.analyze_paired("reference", "target", True)
                self.assertEqual((result["category"], result["source"]), ("loss_fault", "paired_diagnosis"))
                specialist.assert_not_called()
                result = service.analyze_paired("reference", "target", True)
                self.assertEqual((result["category"], result["source"]), ("layer_fault", "model_change"))
                self.assertEqual(result["explanation"], evidence)
                self.assertEqual(specialist.return_value.predict.call_args.args[-2:], (target_context, context))

    def test_network_route_uses_matching_runs_with_optional_model_context(self):
        from sdk.modeldoctor_client import normalize_csv
        from sdk.modeldoctor_client.model_context import MODEL_CONTEXT

        with tempfile.TemporaryDirectory() as directory:
            service, runs = self.paired_fixture(directory)
            service.cpu_telemetry = True
            prefix = "epoch,train_loss,val_loss,train_acc,val_acc\n0,1.5,1.5,.4,.4\n"
            context = {"parameters": 850, "parameterized_modules": 4, "dropout_max": .1, "weight_decay_max": .01}
            target_context = {**context, "dropout_max": .9}
            runs["reference"].update(csv=normalize_csv(prefix + "1,.9,.9,.8,.8\n2,.4,.5,.9,.85\n"),
                                     config={MODEL_CONTEXT: context})
            runs["target"].update(csv=normalize_csv(prefix + "1,1.4,1.4,.4,.4\n2,1.4,1.4,.4,.4\n"),
                                  config={MODEL_CONTEXT: target_context})
            with patch.object(service, "_diagnose_network",
                              return_value=("regularization_fault", {"network_signals": []})) as diagnose:
                result = service.analyze_paired("reference", "target", True)
                self.assertEqual(result["uncertainty_reason"], "missing_training_signals")
                diagnose.assert_not_called()
                service.network_telemetry = True
                result = service.analyze_paired("reference", "target", True)
                self.assertEqual((result["status"], result["category"], result["source"]),
                                 ("suggestion", "regularization_fault", "network"))
                self.assertEqual(diagnose.call_args.args[-2:], (target_context, context))
                runs["target"]["config"]["learning_rate"] = .001
                diagnose.reset_mock()
                result = service.analyze_paired("reference", "target", True)
                self.assertEqual(result["uncertainty_reason"], "missing_training_signals")
                diagnose.assert_not_called()

    def test_paired_analysis_explains_missing_model_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            service, _ = self.paired_fixture(directory)
            with patch("src.modeldoctor.inference.paired_inference.load_paired_model", side_effect=RuntimeError("Installera CatBoost")):
                with self.assertRaisesRegex(ValueError, "Installera CatBoost"):
                    service.analyze_paired("reference", "target", True)

    def test_hybrid_sparse_logs_only_allow_a_measured_hyperparameter_comparison(self):
        from sdk.modeldoctor_client import normalize_csv
        with tempfile.TemporaryDirectory() as directory:
            service, runs = self.paired_fixture(directory)
            service.hybrid_model_dir = Path(directory)
            service.hybrid_telemetry_freeze = Path(directory) / "freeze.json"
            config = {"learning_rate": .01, "batch_size": 32, "epochs": 2}
            curves = "epoch,train_loss,val_loss,train_acc,val_acc\n0,2,2,0.2,0.2\n"
            runs["reference"].update(csv=normalize_csv(curves + "1,0.4,0.5,0.9,0.8\n"), config=config)
            runs["target"].update(csv=normalize_csv(curves + "1,1.4,1.5,0.5,0.4\n"), config=config)
            with patch.object(service, "status", return_value={"paired_available": True}), \
                 patch.object(service, "_diagnose_steps", wraps=service._diagnose_steps) as probe, \
                 patch("src.modeldoctor.inference.hybrid_inference.HybridModel") as load:
                result = service.analyze_paired("reference", "target", True)
                self.assertEqual((result["status"], result["category"]), ("uncertain", None))
                self.assertEqual(result["uncertainty_reason"], "missing_training_signals")
                self.assertIn("mean_grad", result["missing_signals"])
                load.assert_not_called()
                runs["target"]["config"] = {**config, "learning_rate": .0001}
                probe.reset_mock()
                load.return_value.predict.return_value = ("hyperparameter_fault", "catboost")
                result = service.analyze_paired("reference", "target", True)
                self.assertEqual(result["source"], "catboost")
                probe.assert_not_called()
                self.assertFalse(load.call_args.kwargs["enable_llama"])
                self.assertTrue(load.return_value.predict.call_args.kwargs["intervention_only"])

    def test_telemetry_abstains_when_the_observations_match(self):
        with tempfile.TemporaryDirectory() as directory:
            service, runs = self.paired_fixture(directory)
            service.cpu_telemetry = True
            runs["target"]["csv"] = runs["reference"]["csv"]
            result = service.analyze_paired("reference", "target", True)
            self.assertEqual((result["status"], result["category"], result["uncertainty_reason"]),
                             ("uncertain", None, "identical_observations"))
            self.assertIsNone(service.cpu_telemetry_loaded)

    def test_opt_in_paired_telemetry_only_runs_when_hybrid_abstains_without_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            service, runs = self.paired_fixture(directory)
            service.hybrid_model_dir = Path(directory)
            service.hybrid_telemetry_freeze = Path(directory) / "freeze.json"
            service.hybrid_loaded = SimpleNamespace(predict=lambda *args, **kwargs: (None, None))
            with patch.object(service, "status", return_value={"paired_available": True}), \
                 patch("src.modeldoctor.inference.paired_telemetry_inference.PairedTelemetryModel") as load:
                load.return_value.predict.return_value = "optimization_fault"
                result = service.analyze_paired("reference", "target", True)
                self.assertEqual(result["status"], "uncertain")
                load.assert_not_called()
                service.experimental_llama = True
                result = service.analyze_paired("reference", "target", True)
                self.assertEqual((result["status"], result["category"], result["source"]),
                                 ("suggestion", "optimization_fault", "llama"))
                self.assertEqual(set(load.return_value.predict.call_args.args[0]), set(INPUT_COLUMNS))
                runs["target"]["config"] = {"learning_rate": .001}
                result = service.analyze_paired("reference", "target", True)
                self.assertEqual(result["status"], "uncertain")
                service.hybrid_loaded.predict = lambda *args, **kwargs: ("hyperparameter_fault", "catboost")
                result = service.analyze_paired("reference", "target", True)
                self.assertEqual(result["source"], "catboost")
                load.assert_called_once()
                load.return_value.predict.assert_called_once()

    def test_upload_reuses_training_converter_and_model_sees_only_observations(self):
        log, observed = prepare_upload(CSV, "RNN")
        self.assertEqual(observed, log_to_input(read_log(io.StringIO(CSV)), "RNN"))
        self.assertEqual(set(observed), set(INPUT_COLUMNS))
        self.assertEqual(len(log), 50)

    def test_preview_does_not_invent_diagnosis(self):
        with tempfile.TemporaryDirectory() as directory:
            result = ModelDoctorService(directory).analyze(CSV, "RNN")
        self.assertEqual(result["mode"], "preview")
        self.assertIsNone(result["diagnosis"])
        self.assertEqual(result["num_epochs"], 50)
        self.assertEqual(result["curves"]["train_loss"][-1], result["final"]["train_loss"])

    def test_missing_values_remain_null_and_interleaved_epochs_are_rejected(self):
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=["epoch", *CURVES, *DYNAMIC_FEATURES])
        writer.writeheader()
        writer.writerows({"epoch": epoch, **{key: "nan" for key in (*CURVES, *DYNAMIC_FEATURES)}} for epoch in (0, 1))
        with tempfile.TemporaryDirectory() as directory:
            result = ModelDoctorService(directory).analyze(output.getvalue(), "unknown")
        self.assertEqual(result["curves"]["train_loss"], [None, None])
        self.assertEqual(result["data_quality"]["missing_rate"], 1)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            prepare_upload(output.getvalue().replace("\n1,", "\n0,"), "RNN")

    def test_saved_adapter_connection_uses_strict_category_parser_and_caches_model(self):
        with tempfile.TemporaryDirectory() as directory:
            service = ModelDoctorService(directory)
            with patch.object(service, "status", return_value={"available": True}), \
                 patch.dict("sys.modules", torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))), \
                 patch("src.modeldoctor.inference.adapter_inference.load_saved_adapter", return_value=("model", "tokenizer", {"curve_points": 12, "max_length": 4096})) as loader, \
                 patch("src.modeldoctor.inference.adapter_inference.predict_rows", return_value=["Diagnosis: weight_fault"]) as predict:
                result = service.analyze(CSV, "RNN")
                service.analyze(CSV, "RNN")
                self.assertEqual(result["mode"], "llama")
                self.assertEqual(result["diagnosis"], "weight_fault")
                self.assertEqual(set(predict.call_args.args[2][0]), set(INPUT_COLUMNS))
                loader.assert_called_once()
                predict.return_value = ["Diagnosis: overfitting"]
                with self.assertRaisesRegex(ValueError, "giltig kategori"):
                    service.analyze(CSV, "RNN")


class WebHTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.service = ModelDoctorService(cls.temporary.name)
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, service=cls.service))
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()
        cls.temporary.cleanup()

    def request(self, method, path, value=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port)
        try:
            connection.request(method, path, body=json.dumps(value) if value is not None else None,
                               headers=headers or {"Content-Type": "application/json"})
            response = connection.getresponse()
            return response.status, response.read().decode("utf-8")
        finally:
            connection.close()

    def test_status_upload_and_local_configuration(self):
        status, body = self.request("GET", "/api/status")
        self.assertEqual(status, 200)
        self.assertFalse(json.loads(body)["available"])
        status, body = self.request("POST", "/api/analyze", {"api_version": 1, "csv": CSV, "architecture": "RNN", "diagnosis": "loss_fault"})
        self.assertEqual(status, 200)
        self.assertIsNone(json.loads(body)["diagnosis"])
        self.assertEqual(self.request("GET", "/")[0], 200)
        self.assertIn("ENABLED = true", self.request("GET", "/config.js")[1])

    def test_minimal_csv_returns_critical_measurement_over_http(self):
        csv_text = (ROOT / "examples/non_finite.csv").read_text(encoding="utf-8")
        status, body = self.request("POST", "/api/analyze", {"api_version": 1, "csv": csv_text, "architecture": "unknown"})
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertEqual(result["mode"], "critical")
        self.assertEqual(result["numerical_issues"][0]["first_epoch"], 14)
        self.assertEqual(result["numerical_issues"][0]["last_finite"], .4281)

    def test_invalid_requests_and_cross_origin_writes_are_rejected(self):
        self.assertEqual(self.request("POST", "/api/analyze", {"csv": "bad"})[0], 400)
        self.assertEqual(self.request("POST", "/api/analyze", {"api_version": 2})[0], 400)
        self.assertEqual(self.request("POST", "/api/analyze", {}, {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.request("POST", "/api/analyze", {}, {"Content-Type": "application/json", "Origin": "https://other.example"})[0], 403)
        self.assertEqual(self.request("POST", "/api/no-such-endpoint", {})[0], 404)

    def test_paired_endpoint_uses_the_same_origin_check_and_passes_explicit_reference(self):
        payload = {"api_version": 1, "reference_run_id": "a", "target_run_id": "b", "trusted_reference": True}
        with patch.object(self.service, "analyze_paired", return_value={"status": "uncertain", "category": None}) as analyze:
            status, body = self.request("POST", "/api/paired-analyze", payload)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["status"], "uncertain")
            analyze.assert_called_once_with("a", "b", True)
            self.assertEqual(self.request("POST", "/api/paired-analyze", payload,
                {"Content-Type": "application/json", "Origin": "https://other.example"})[0], 403)

    def test_sparse_runs_remain_readable_after_http_diagnosis_abstains(self):
        from src.modeldoctor.storage.run_store import RunStore
        from sdk.modeldoctor_client import normalize_csv

        with tempfile.TemporaryDirectory() as work, patch.object(self.service, "cpu_telemetry", True), \
                patch.object(self.service, "run_store", RunStore(Path(work) / "runs.db")):
            for name, loss, signal in (("saved-reference", ".48", "mean_gradient"),
                                       ("saved-target", ".91", "std_grad")):
                status, _ = self.request("POST", "/api/runs", {
                    "run_id": name, "status": "completed", "project": "test", "dataset": "same split",
                    "architecture": "FNN", "metric_name": "accuracy",
                    "csv": normalize_csv(f"epoch,train_loss,val_loss,{signal}\n0,1,1,0\n1,.7,{loss},\n"),
                })
                self.assertEqual(status, 200)
            status, body = self.request("POST", "/api/paired-analyze", {
                "reference_run_id": "saved-reference", "target_run_id": "saved-target", "trusted_reference": True})
            result = json.loads(body)
            self.assertEqual((status, result["status"], result["uncertainty_reason"]),
                             (200, "uncertain", "missing_training_signals"))
            missing = result["missing_signals_by_run"]
            self.assertIn("std_grad", missing["reference"])
            self.assertNotIn("mean_gradient", missing["reference"])
            self.assertIn("mean_gradient", missing["target"])
            self.assertNotIn("std_grad", missing["target"])
            self.assertEqual(result["missing_signals"], sorted(set(missing["reference"]) | set(missing["target"])))
            self.assertNotIn("adjusted_lr", result["missing_signals"])
            status, body = self.request("GET", "/api/runs/saved-target")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["report"]["curves"]["val_loss"], [1., .91])

    def test_paired_endpoint_detects_carry_over_from_saved_window_measurements(self):
        from src.modeldoctor.storage.run_store import RunStore
        from sdk.modeldoctor_client import normalize_csv

        with tempfile.TemporaryDirectory() as work, patch.object(self.service, "cpu_telemetry", True), \
                patch.object(self.service, "run_store", RunStore(Path(work) / "runs.db")):
            for name, middle, last in (("saved-reference", 0, 0), ("saved-target", 5, 7)):
                text = ("epoch,train_loss,val_loss,reset_windows,reset_windows_with_gradients\n"
                        f"3,1,1,4,0\n10,.8,.7,5,{middle}\n15,.7,.5,7,{last}\n")
                status, _ = self.request("POST", "/api/runs", {
                    "run_id": name, "status": "completed", "project": "test", "dataset": "same split",
                    "architecture": "FNN", "metric_name": "accuracy", "csv": normalize_csv(text),
                })
                self.assertEqual(status, 200)
            status, body = self.request("POST", "/api/paired-analyze", {
                "reference_run_id": "saved-reference", "target_run_id": "saved-target", "trusted_reference": True})
            result = json.loads(body)
            self.assertEqual((status, result["category"], result["source"]),
                             (200, "optimization_fault", "gradient_reset"))
            self.assertEqual(result["explanation"]["step_follow_up"], "gradients_carried_between_updates")
            self.assertEqual((result["explanation"]["step_signals"][0]["reference"],
                              result["explanation"]["step_signals"][0]["target"]), (0, .75))
            self.assertEqual(result["explanation"]["gradient_reset"], {
                "measured_windows_per_run": 16, "reference_windows_with_gradients": 0,
                "target_windows_with_gradients": 12, "first_target_epoch": 10,
            })


if __name__ == "__main__":
    unittest.main()
