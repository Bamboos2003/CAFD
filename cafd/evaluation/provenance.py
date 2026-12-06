import hashlib
import json
import os
import platform
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path


SCHEMA_VERSION = 1
MANIFEST_FILENAME = "evaluation_manifest.json"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _args_dict(args):
    if isinstance(args, dict):
        return _json_safe(args)
    return _json_safe(vars(args))


def _display_path(path):
    if path is None:
        return None
    value = str(path)
    if os.path.isabs(value) or os.path.exists(value):
        return str(Path(value).resolve())
    return value


def _file_record(path):
    if not path:
        return None
    path = Path(path)
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
    } if path.is_file() else None


def _evaluation_dependency_records(evaluator_path):
    if not evaluator_path:
        return {}
    evaluation_dir = Path(evaluator_path).resolve().parent
    records = {}
    for filename in (
        "benchmark_adapters.py",
        "strict_video_reader.py",
        "result_journal.py",
        "option_metrics.py",
        "accuracy_metrics.py",
        "evaluation_subset.py",
    ):
        record = _file_record(evaluation_dir / filename)
        if record is not None:
            records[filename] = record
    return records


def _read_json(path):
    if not path or not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _count_jsonl(path):
    if not path or not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _derive_distillation_loss(config, mode):
    explicit = config.get("distillation_loss")
    if explicit is not None:
        return explicit, "experiment_config.distillation_loss"
    if mode == "off_policy_hard":
        return "hard_kd", "experiment_config.distillation_mode"
    beta = config.get("jsd_beta")
    if beta == 0.0:
        return "forward_kl", "derived_from_experiment_config.jsd_beta"
    if beta == 1.0:
        return "reverse_kl", "derived_from_experiment_config.jsd_beta"
    if beta == 0.5:
        return "jsd", "derived_from_experiment_config.jsd_beta"
    if beta is not None:
        return f"generalized_jsd_beta_{beta}", "derived_from_experiment_config.jsd_beta"
    return None, "unavailable"


def summarize_training_config(config, *, seats=False):
    if not config:
        return {"metadata_available": False}

    training_objective = config.get("training_objective")
    if training_objective is not None:
        mode = "supervised_finetuning"
        mode_source = "experiment_config.training_objective"
        loss = training_objective
        loss_source = "experiment_config.training_objective"
    else:
        mode = config.get("distillation_mode", "on_policy_soft")
        mode_source = (
            "experiment_config.distillation_mode"
            if "distillation_mode" in config
            else "legacy_default_on_policy_soft"
        )
        loss, loss_source = _derive_distillation_loss(config, mode)

    train_manifest = config.get("train_manifest")
    world_size = config.get("world_size")
    per_device_batch = config.get("per_device_train_batch_size")
    accumulation = config.get("gradient_accumulation_steps")
    effective_batch = None
    if all(isinstance(value, int) for value in (world_size, per_device_batch, accumulation)):
        effective_batch = world_size * per_device_batch * accumulation

    summary = {
        "metadata_available": True,
        "compression_method": config.get("compression_method"),
        "train_retained_ratio": config.get("retained_ratio"),
        "distillation_mode": mode,
        "distillation_mode_source": mode_source,
        "distillation_loss": loss,
        "distillation_loss_source": loss_source,
        "teacher_privileged_information": config.get(
            "teacher_privileged_information"
        ),
        "teacher_full_tokens": config.get("teacher_full_tokens"),
        "teacher_mode": config.get("teacher_mode"),
        "train_seed": config.get("seed"),
        "training_world_size": world_size,
        "per_device_train_batch_size": per_device_batch,
        "gradient_accumulation_steps": accumulation,
        "effective_global_batch_size": effective_batch,
        "num_train_epochs": config.get("num_train_epochs"),
        "total_training_steps": config.get("total_training_steps"),
        "train_manifest": _display_path(train_manifest),
        "train_manifest_sha256": config.get("train_manifest_sha256"),
        "train_manifest_records": _count_jsonl(train_manifest),
    }
    if seats:
        summary.update(
            train_seats_video_ratio=config.get("seats_video_ratio"),
            train_seats_audio_ratio=config.get("seats_audio_ratio"),
        )
    return summary


def _checkpoint_files(args_map, checkpoint_metadata):
    load_lora = bool(args_map.get("load_lora_separately", 0))
    model_path = args_map.get("model_path")
    adapter_path = args_map.get("adapter_path")
    metadata_root = adapter_path if load_lora else model_path
    metadata_path = (
        os.path.join(metadata_root, "experiment_config.json")
        if metadata_root
        else None
    )
    if checkpoint_metadata is None:
        checkpoint_metadata = _read_json(metadata_path)

    merge_report_path = None
    for root in (model_path, metadata_root):
        candidate = os.path.join(root, "merge_report.json") if root else None
        if candidate and os.path.isfile(candidate):
            merge_report_path = candidate
            break
    merge_report = _read_json(merge_report_path)

    return {
        "model_path": _display_path(model_path),
        "load_lora_separately": load_lora,
        "adapter_path": _display_path(adapter_path),
        "metadata_path": _display_path(metadata_path),
        "metadata_sha256": (
            sha256_file(metadata_path)
            if metadata_path and os.path.isfile(metadata_path)
            else None
        ),
        "experiment_config": checkpoint_metadata,
        "merge_report_path": _display_path(merge_report_path),
        "merge_report_sha256": (
            sha256_file(merge_report_path) if merge_report_path else None
        ),
        "merge_report": merge_report,
    }


def build_evaluation_manifest(
    args,
    output_dir,
    checkpoint_metadata=None,
    evaluator_path=None,
    provenance_source="live_evaluation",
):
    args_map = _args_dict(args)
    checkpoint = _checkpoint_files(args_map, checkpoint_metadata)
    helper_path = Path(__file__).resolve()
    evaluator_sha256 = (
        sha256_file(evaluator_path)
        if evaluator_path and os.path.isfile(evaluator_path)
        else None
    )
    evaluation = {
        "benchmark": args_map.get("benchmark", "worldsense"),
        "run_name": args_map.get("run_name"),
        "eval_seed": args_map.get("seed"),
        "compression_method": args_map.get("compression_method"),
        "eval_retained_ratio": args_map.get("retained_ratio"),
        "quality_metrics": args_map.get("quality_metrics"),
        "annotation": _file_record(args_map.get("data_path")),
        "arguments": args_map,
    }
    seats = args_map.get("compression_method") == "seats"
    if seats:
        evaluation.update(
            eval_seats_video_ratio=args_map.get("seats_video_ratio"),
            eval_seats_audio_ratio=args_map.get("seats_audio_ratio"),
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "initialized",
        "provenance_source": provenance_source,
        "created_at_utc": _utc_now(),
        "output_dir": str(Path(output_dir).resolve()),
        "evaluation": evaluation,
        "checkpoint": checkpoint,
        "training": summarize_training_config(checkpoint["experiment_config"], seats=seats),
        "runtime": {
            "hostname": socket.gethostname(),
            "python_version": sys.version,
            "platform": platform.platform(),
        },
        "code_provenance": {
            "evaluator_path": _display_path(evaluator_path),
            "evaluator_sha256": evaluator_sha256,
            "provenance_helper_path": str(helper_path),
            "provenance_helper_sha256": sha256_file(helper_path),
            "evaluation_dependencies": _evaluation_dependency_records(
                evaluator_path
            ),
        },
    }


def _atomic_write_json(path, payload, overwrite):
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(path)
    temporary_path = f"{path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
    os.replace(temporary_path, path)


def write_evaluation_manifest(
    args,
    output_dir,
    checkpoint_metadata=None,
    evaluator_path=None,
    provenance_source="live_evaluation",
    overwrite=False,
):
    manifest = build_evaluation_manifest(
        args=args,
        output_dir=output_dir,
        checkpoint_metadata=checkpoint_metadata,
        evaluator_path=evaluator_path,
        provenance_source=provenance_source,
    )
    manifest_path = os.path.join(output_dir, MANIFEST_FILENAME)
    from cafd.evaluation.evaluation_resume import preserve_attempt_history
    manifest = preserve_attempt_history(manifest_path, manifest)
    _atomic_write_json(manifest_path, manifest, overwrite=overwrite)
    return manifest_path


def finalize_evaluation_manifest(manifest_path):
    manifest = _read_json(manifest_path)
    if manifest is None:
        raise FileNotFoundError(manifest_path)
    output_dir = manifest["output_dir"]
    artifacts = {}
    benchmark_log = f"eval_{manifest['evaluation']['benchmark']}.log"
    for filename in (
        "evaluation_results.json",
        "accuracy_metrics.json",
        benchmark_log,
    ):
        path = os.path.join(output_dir, filename)
        if os.path.isfile(path):
            artifacts[filename] = {
                "path": str(Path(path).resolve()),
                "size_bytes": os.path.getsize(path),
                "sha256": sha256_file(path),
            }
    metrics = _read_json(os.path.join(output_dir, "accuracy_metrics.json"))
    manifest["status"] = "completed"
    manifest["completed_at_utc"] = _utc_now()
    manifest["artifacts"] = artifacts
    if metrics is not None:
        manifest["evaluation"]["total_samples"] = metrics.get("total_samples")
        manifest["evaluation"]["overall_accuracy"] = metrics.get(
            "overall_accuracy"
        )
    _atomic_write_json(manifest_path, manifest, overwrite=True)
    return manifest
