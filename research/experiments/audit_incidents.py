"""Replay reported faults through the saved-run API and measure valid abstentions."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.modeldoctor.telemetry.fault_data import CURVES
from src.modeldoctor.storage.run_store import RunStore
from sdk.modeldoctor_client import COLUMNS, csv_text, normalize_csv
from sdk.modeldoctor_client.gradient_reset_probe import RESET_COLUMNS
from sdk.modeldoctor_client.step_probe import PROBE_COLUMNS, StepProbe
from src.modeldoctor.api.web_service import ModelDoctorService


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURES = ROOT / "runs/incident_audit_v1/fixtures.json"
FREEZE = ROOT / "research/results/paired_evidence_v1/freeze.json"
HYBRID = ROOT / "models/modeldoctor_hybrid_v2"
ADAPTER = ROOT / "models/modeldoctor_overnight_v5"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def polynomial_run(seed, repaired, *, alternate_init=False):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from research.experiments.replay_missing_backward_incident import design, regression_metrics

    torch.manual_seed(seed)
    tx, ty = design(torch.rand(120, 1) * 2)
    vx, vy = design(torch.linspace(.01, 1.99, 60).reshape(-1, 1))
    if alternate_init:
        torch.manual_seed(seed + 1000)
    model = nn.Linear(4, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=.1)
    probe = StepProbe(model)
    log = []
    for epoch in range(800):
        if repaired:
            F.mse_loss(model(tx).flatten(), ty).backward()
        with probe.measure():
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        row = {"epoch": epoch, **probe.end_epoch()}
        with torch.no_grad():
            for name, x, y in (("train", tx, ty), ("val", vx, vy)):
                row.update({f"{name}_{key}": value for key, value in regression_metrics(model(x).flatten(), y).items()})
        log.append(row)
    return log


def ambiguity_controls():
    import torch
    from torch import nn
    from torch.nn import functional as F

    train = torch.linspace(-1, 1, 80).reshape(-1, 1)
    validation = torch.linspace(-.97, .97, 60).reshape(-1, 1)
    results = {}
    for case in ("missing_step", "zero_initialization", "healthy"):
        torch.manual_seed(142)
        model = nn.Sequential(nn.Linear(1, 8, bias=False), nn.ReLU(), nn.Linear(8, 1, bias=False))
        with torch.no_grad():
            model[-1].weight.zero_()
            if case == "zero_initialization":
                model[0].weight.zero_()
        optimizer = torch.optim.Adam(model.parameters(), lr=.05)
        probe = StepProbe(model)
        rows = []
        for epoch in range(30):
            optimizer.zero_grad(set_to_none=True)
            F.mse_loss(model(train), train).backward()
            with probe.measure():
                if case != "missing_step":
                    optimizer.step()
            row = {"epoch": epoch, **probe.end_epoch()}
            with torch.no_grad():
                for name, x in (("train", train), ("val", validation)):
                    error = (model(x) - x).abs()
                    row.update({f"{name}_loss": float(error.square().mean()),
                                f"{name}_acc": float((error < .1).float().mean())})
            rows.append(row)
        results[case] = rows
    first, second = (as_csv(results[name], curves_only=True) for name in ("missing_step", "zero_initialization"))
    if first != second or results["healthy"][-1]["val_loss"] >= .1 * results["missing_step"][-1]["val_loss"]:
        raise ValueError("The controlled ambiguity or its healthy run did not reproduce.")
    return results


def as_csv(rows, *, curves_only=False, omit_resets=False):
    columns = ("epoch", *CURVES) if curves_only else (*COLUMNS, *PROBE_COLUMNS)
    if not curves_only and not omit_resets and any("reset_windows" in row for row in rows):
        columns += RESET_COLUMNS
    return normalize_csv(csv_text([{key: row.get(key, "") for key in columns} for row in rows], columns))


def pair(incident, seed, expected, target, reference, architecture="FNN", metric="regression 1-MAPE", **settings):
    return {"incident": incident, "seed": seed, "expected": expected, "target": target, "reference": reference,
            "architecture": architecture, "metric": metric, **settings}


def collect(mnist, destination, *, measure_resets=False):
    import torch
    from research.experiments.replay_mnist_zero_grad import load_mnist, replay

    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_mnist(mnist, device)
    seeds = (7, 42, 113)
    incident_pairs = []
    mnist_pairs = []
    rate_pairs = []
    rate_dir = ROOT / "research/results/real_learning_rate_v1"
    rate = json.loads((rate_dir / "report.json").read_text(encoding="utf-8"))
    for seed in seeds:
        broken, reference = (polynomial_run(seed, fixed) for fixed in (False, True))
        alternative = polynomial_run(seed, True, alternate_init=True)
        if reference[-1]["val_loss"] >= .05 * broken[-1]["val_loss"]:
            raise ValueError("The backward repair did not reproduce.")
        incident_pairs.extend((
            pair("missing_backward", seed, "optimization_fault", broken, reference),
            pair("missing_backward", seed, None, alternative, reference),
        ))
        broken, reference = (replay(data, seed, fixed, include_log=True, measure_resets=measure_resets)
                             for fixed in (False, True))
        if reference["assessment_accuracy"] - broken["assessment_accuracy"] < .05:
            raise ValueError("The gradient reset repair did not reproduce.")
        mnist_pairs.append((seed, broken["log"], reference["log"]))
        rate_logs = []
        for name in ("reported", "accepted_fix"):
            with (rate_dir / f"{name}_{seed}.csv").open(encoding="utf-8", newline="") as file:
                rate_logs.append(list(csv.DictReader(file)))
        rate_pairs.append((seed, *rate_logs))
        print(f"Prepared seed {seed}", flush=True)
    for incident, runs, architecture, metric, config in (
        ("missing_zero_grad", mnist_pairs, "CNN", "accuracy", {}),
        ("low_learning_rate", rate_pairs, "FNN", "regression 1-MAPE", rate),
    ):
        for index, (seed, broken, reference) in enumerate(runs):
            alternative = runs[(index + 1) % len(runs)][2]
            label = "hyperparameter_fault" if config else "optimization_fault"
            baseline = config.get("reference_config", {})
            incident_pairs.append(pair(incident, seed, label, broken, reference, architecture, metric,
                                       target_config=config.get("target_config", {}), reference_config=baseline))
            incident_pairs.append(pair(incident, seed, None, alternative, reference, architecture, metric,
                                       target_config=baseline, reference_config=baseline))
    save(destination, {"device": device, "torch": torch.__version__, "pairs": incident_pairs,
                       "ambiguity": ambiguity_controls()})


def inspect_pair(service, case, view, run_tag, *, omit_resets=False):
    ids = []
    for side in ("reference", "target"):
        run_id = f"{run_tag}-{side}"
        rows = case[side]
        run = service.ingest({"run_id": run_id, "project": "incident-audit", "dataset": "matched-data",
                              "architecture": case["architecture"], "metric_name": case["metric"],
                              "status": "completed", "config": case.get(f"{side}_config", {}) if view == "available" else {},
                              "csv": as_csv(rows, curves_only=view == "curves", omit_resets=omit_resets)})["run"]
        stored = service.run_store.get(run_id)
        if stored["input_sha256"] != run["input_sha256"] or any(
                curve != [float(r[key]) for r in rows] for key, curve in stored["report"]["curves"].items()):
            raise ValueError("Stored measurements differ from the run log.")
        ids.append(run_id)
    try:
        result = service.analyze_paired(*ids, trusted_reference=True)
    except ValueError as error:
        if "uppmätta interna träningssignaler" not in str(error) and "olika mätningar" not in str(error):
            raise
        return {"status": "rejected", "category": None, "source": None, "detail": str(error)}
    return {key: result.get(key) for key in ("status", "category", "source", "uncertainty_reason")}


def evaluate(fixtures, destination, *, omit_resets=False):
    data = json.loads(fixtures.read_text(encoding="utf-8"))
    rows = []
    with TemporaryDirectory() as work:
        service = ModelDoctorService(run_store=RunStore(Path(work) / "runs.db"), hybrid_model_dir=HYBRID,
                                     hybrid_adapter_dir=ADAPTER, hybrid_telemetry_freeze=FREEZE,
                                     experimental_llama=True)
        for index, case in enumerate(data["pairs"]):
            for view in ("curves", "available"):
                result = inspect_pair(service, case, view, f"{index}-{view}", omit_resets=omit_resets)
                rows.append({**{key: case[key] for key in ("incident", "seed", "expected")}, "view": view, **result})
        same = data["ambiguity"]
        example = pair("controlled_ambiguity", 142, None, same["missing_step"], same["zero_initialization"],
                       metric="fraction within tolerance")
        ambiguity = inspect_pair(service, example, "curves", "ambiguity")
    summary = {}
    for view in ("curves", "available"):
        examples = [row for row in rows if row["view"] == view]
        groups = {}
        for row in examples:
            if row["expected"] is not None:
                groups.setdefault(row["incident"], []).append(row)
        summary[view] = {
            "incident_groups": len(groups),
            "incident_groups_correct_on_all_seeds": sum(all(r["category"] == r["expected"] for r in group)
                                                         for group in groups.values()),
            "correct_fault_runs": sum(r["expected"] is not None and r["category"] == r["expected"] for r in examples),
            "false_alarms_on_repaired_controls": sum(r["expected"] is None and r["status"] == "suggestion" for r in examples),
            "uncertain": sum(r["status"] == "uncertain" for r in examples),
            "rejected": sum(r["status"] == "rejected" for r in examples),
        }
    files = (ROOT / "src/modeldoctor/api/web_service.py", ROOT / "src/modeldoctor/storage/run_store.py", ROOT / "src/modeldoctor/telemetry/fault_data.py",
             ROOT / "models/modeldoctor_step_probe_v1/model.json", FREEZE, HYBRID / "policy.json",
             HYBRID / "intervention.cbm", ADAPTER / "adapter_model.safetensors")
    from src.modeldoctor.diagnostics.gradient_reset_diagnostics import MODEL_PATH as RESET_MODEL_PATH
    if RESET_MODEL_PATH.is_file():
        files += (RESET_MODEL_PATH, ROOT / "src/modeldoctor/diagnostics/gradient_reset_diagnostics.py",
                  ROOT / "sdk/modeldoctor_client/gradient_reset_probe.py")
    save(destination, {"fixture_sha256": digest(fixtures), "device": data["device"], "torch": data["torch"],
                       "omit_reset_telemetry": omit_resets,
                       "artifacts": {file.relative_to(ROOT).as_posix(): digest(file) for file in files}, "summary": summary,
                       "ambiguity": {**ambiguity, "metric_logs_identical": True,
                                     "causes": ["optimizer_step_skipped", "all_weights_initialized_to_zero"],
                                     "healthy_final_validation_loss": same["healthy"][-1]["val_loss"],
                                     "faulty_final_validation_loss": same["missing_step"][-1]["val_loss"]},
                       "predictions": rows})
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--collect", type=Path, metavar="MNIST_NPZ")
    mode.add_argument("--report", type=Path)
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--measure-resets", action="store_true", help="Collect optional reset telemetry for MNIST")
    parser.add_argument("--omit-reset-telemetry", action="store_true", help="Score the same fixtures without reset columns")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, args.fixtures, measure_resets=args.measure_resets)
    else:
        evaluate(args.fixtures, args.report, omit_resets=args.omit_reset_telemetry)
