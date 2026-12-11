"""Prepare the private ModelDoctor inference artifacts for a server checkout."""

import argparse
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "chat_template.jinja",
                 "modeldoctor_config.json", "tokenizer.json", "tokenizer_config.json")
HYBRID_FILES = ("comparison_head.safetensors", "hyperparameter.cbm", "intervention.cbm", "policy.json")
BASE_FILES = ("config.json", "generation_config.json", "model.safetensors", "special_tokens_map.json",
              "tokenizer_config.json", "tokenizer.json")


def package(output, base_snapshot):
    models = ROOT / "models"
    sources = {}
    for folder, files in (
        ("modeldoctor_hybrid_v2", HYBRID_FILES),
        ("modeldoctor_overnight_v5", ADAPTER_FILES),
        ("llama_paired_evidence_v1", (*ADAPTER_FILES, "paired_readout.safetensors")),
    ):
        for name in files:
            relative = Path("models") / folder / name
            sources[relative.as_posix()] = ROOT / relative
    if base_snapshot is not None:
        settings = json.loads((models / "modeldoctor_overnight_v5/modeldoctor_config.json").read_text(encoding="utf-8"))
        revision = settings["base_model_revision"]
        if base_snapshot.name != revision:
            raise ValueError(f"Use the official local Hugging Face snapshot {revision}.")
        base = Path("hf-cache") / ("models--" + settings["base_model"].replace("/", "--")) / "snapshots" / revision
        sources.update({(base / name).as_posix(): base_snapshot / name for name in BASE_FILES})
    for source in sources.values():
        if not source.is_file():
            raise FileNotFoundError(source)
    with tarfile.open(output, "x", dereference=True) as archive:
        for name, source in sources.items():
            archive.add(source, arcname=name, recursive=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-snapshot", type=Path)
    args = parser.parse_args()
    package(args.out, args.base_snapshot)
