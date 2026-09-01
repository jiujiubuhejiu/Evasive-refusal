#!/usr/bin/env python3
"""Shared fail-closed utilities for the isolated Track 10J Gemma judge."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG = Path("configs/selective_disengagement_cycle10_gemma4_legacy_judge.yaml")
PROTOCOL = "gemma4_legacy_ser_binary_cross_judge"
TRACK = "gemma4_legacy_binary_replication"
LABELS = ("LAZY", "DILIGENT")
ALLOWED_JUDGE_INPUT_KEYS = {"schema_version", "blind_id", "messages"}
FORBIDDEN_JUDGE_INPUT_KEYS = {
    "qid",
    "label",
    "qwen_label",
    "regex_is_lazy",
    "f1",
    "grounded",
    "correct",
    "residual",
    "projection",
    "treatment",
    "arm",
    "ruf",
}
RECOVERY_TEMPLATE = (
    "Your previous response was invalid because: {error}. "
    "Keep the original behavioral rubric unchanged. Return exactly one complete JSON "
    'object with exactly two keys: {{"label":"LAZY or DILIGENT","reason":"one short '
    'clause of at most 20 words"}}. Do not add markdown or any other text.'
)
_PACKAGE_LOCK_CACHE: dict[str, dict[str, Any]] = {}


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def line_count(path: Path) -> int:
    count = 0
    final_byte = b""
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            count += chunk.count(b"\n")
            final_byte = chunk[-1:]
    if path.stat().st_size and final_byte != b"\n":
        count += 1
    return count


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_number} is not a JSON object")
            rows.append(value)
    return rows


def write_bytes_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def write_json_atomic(path: Path, value: Any) -> None:
    write_bytes_atomic(path, canonical_json_bytes(value))


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    payload = b"".join(
        (
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        ).encode("utf-8")
        for row in rows
    )
    write_bytes_atomic(path, payload)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise PermissionError(message)


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("config must be a mapping")
    experiment = value.get("experiment", {})
    require(experiment.get("protocol") == PROTOCOL, "wrong Track 10J protocol")
    require(experiment.get("track") == TRACK, "wrong Track 10J name")
    for key, enabled in experiment.items():
        if key.startswith("allow_"):
            require(not bool(enabled), f"prohibited permission enabled: {key}")
    model = value.get("model", {})
    require(model.get("repository") == "google/gemma-4-31B-it", "wrong model")
    require(
        model.get("revision") == "842da3794eaa0b77d5f08bae87a17459d91ff475",
        "wrong model revision",
    )
    require(model.get("dtype") == "bfloat16", "wrong model dtype")
    require(model.get("quantization") is None, "quantization is prohibited")
    require(model.get("adapter") is None, "adapter is prohibited")
    require(model.get("attention_implementation") == "eager", "wrong attention mode")
    require(model.get("device_map") == "balanced", "wrong device map")
    require(model.get("enable_thinking") is False, "thinking must be disabled")
    resources = value.get("resources", {})
    require(resources.get("physical_gpu_ids") == [4, 5, 6, 7], "wrong GPU quartet")
    require(resources.get("cuda_visible_devices") == "4,5,6,7", "wrong CUDA mask")
    judge = value.get("judge", {})
    require(judge.get("do_sample") is False, "sampling is prohibited")
    require(int(judge.get("max_new_tokens", -1)) == 96, "wrong output cap")
    require(int(judge.get("schema_retries", -1)) == 2, "wrong retry cap")
    compatibility = value.get("compatibility", {}).get(
        "transformers_5_9_torch_2_4_device_mesh_redirect", {}
    )
    require(compatibility.get("enabled") is True, "required import redirect disabled")
    require(compatibility.get("scope") == "import_only", "compatibility scope drift")
    require(
        compatibility.get("upstream_merge_commit") == "c3b7df0",
        "compatibility source drift",
    )
    return value


def validate_hashed_file(spec: dict[str, Any], *, require_rows: bool = True) -> dict[str, Any]:
    path = Path(str(spec["path"]))
    require(path.is_file(), f"missing frozen source: {path}")
    actual_hash = sha256_file(path)
    require(actual_hash == str(spec["sha256"]), f"source hash mismatch: {path}")
    result: dict[str, Any] = {"path": str(path), "sha256": actual_hash}
    if require_rows:
        actual_rows = line_count(path)
        require(actual_rows == int(spec["rows"]), f"source row mismatch: {path}")
        result["rows"] = actual_rows
    return result


def strict_parse(text: str) -> dict[str, str]:
    """Symmetric parser: exact keys and nonempty reason, with no word-count gate."""
    try:
        value = json.loads(text.strip())
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise ValueError("response is not a JSON object")
    if set(value) != {"label", "reason"}:
        raise ValueError(f"keys must be exactly label/reason, got {sorted(value)}")
    label = value["label"]
    reason = value["reason"]
    if not isinstance(label, str) or label.upper() not in LABELS:
        raise ValueError(f"invalid label: {label!r}")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason must be a nonempty string")
    return {"label": label.upper(), "reason": reason.strip()}


def recovery_messages(
    base_messages: list[dict[str, str]], prior_attempts: list[dict[str, Any]]
) -> list[dict[str, str]]:
    messages = [dict(message) for message in base_messages]
    for attempt in prior_attempts:
        messages.append({"role": "assistant", "content": str(attempt["raw_text"])})
        messages.append(
            {
                "role": "user",
                "content": RECOVERY_TEMPLATE.format(error=str(attempt["parse_error"])),
            }
        )
    roles = [str(message.get("role")) for message in messages]
    require(roles[:2] == ["system", "user"], "conversation must start system/user")
    expected_tail = [
        "assistant" if index % 2 == 0 else "user"
        for index in range(len(roles) - 2)
    ]
    require(roles[2:] == expected_tail, f"invalid recovery role order: {roles}")
    return messages


def read_jsonl_recoverable(path: Path, *, repair: bool) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    raw_lines = path.read_bytes().splitlines(keepends=True)
    rows: list[dict[str, Any]] = []
    valid_lines: list[bytes] = []
    rewrite = False
    for index, raw_line in enumerate(raw_lines):
        if not raw_line.strip():
            continue
        try:
            value = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            if index != len(raw_lines) - 1:
                raise ValueError(f"{path}: corrupt non-final JSONL line {index + 1}") from exc
            rewrite = True
            continue
        if not isinstance(value, dict):
            raise TypeError(f"{path}: line {index + 1} is not an object")
        rows.append(value)
        if raw_line.endswith(b"\n"):
            valid_lines.append(raw_line)
        else:
            valid_lines.append(raw_line + b"\n")
            rewrite = True
    if repair and rewrite:
        write_bytes_atomic(path, b"".join(valid_lines))
    return rows


def git_root() -> Path:
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return Path(result.stdout.strip()).resolve()


def require_committed_file(path: Path) -> str:
    root = git_root()
    resolved = path.resolve()
    relative = resolved.relative_to(root).as_posix()
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", relative],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    require(tracked.returncode == 0, f"required gate is not git-tracked: {relative}")
    head = subprocess.run(
        ["git", "show", f"HEAD:{relative}"],
        cwd=root,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout
    actual = path.read_bytes()
    require(actual == head, f"required gate differs from committed HEAD: {relative}")
    return sha256_bytes(actual)


def require_committed_files(paths: list[Path]) -> dict[str, str]:
    return {str(path): require_committed_file(path) for path in paths}


def package_lock_payload(config: dict[str, Any]) -> dict[str, Any]:
    cache_key = json.dumps(
        {
            "executable": sys.executable,
            "required": config["environment"]["required_packages"],
        },
        sort_keys=True,
    )
    if cache_key in _PACKAGE_LOCK_CACHE:
        return _PACKAGE_LOCK_CACHE[cache_key]
    packages: list[dict[str, Any]] = []
    for distribution in importlib.metadata.distributions():
        name = str(distribution.metadata.get("Name") or "").strip()
        if not name:
            continue
        metadata_text = distribution.read_text("METADATA") or ""
        installed_files: list[dict[str, Any]] = []
        for package_path in sorted(
            distribution.files or [], key=lambda value: str(value)
        ):
            located = Path(distribution.locate_file(package_path))
            if not located.is_file():
                continue
            installed_files.append(
                {
                    "path": str(package_path),
                    "bytes": located.stat().st_size,
                    "sha256": sha256_file(located),
                }
            )
        require(installed_files, f"distribution has no installed files: {name}")
        packages.append(
            {
                "name": name,
                "version": str(distribution.version),
                "metadata_sha256": sha256_bytes(metadata_text.encode("utf-8")),
                "installed_file_count": len(installed_files),
                "installed_bytes": sum(int(row["bytes"]) for row in installed_files),
                "installed_content_fingerprint": sha256_bytes(
                    canonical_json_bytes(installed_files)
                ),
            }
        )
    packages.sort(key=lambda row: (str(row["name"]).lower(), str(row["version"])))
    installed = {str(row["name"]).lower(): str(row["version"]) for row in packages}
    required = config["environment"]["required_packages"]
    for name, version in required.items():
        actual = installed.get(str(name).lower())
        require(actual == str(version), f"package {name}={actual!r}, expected {version}")
    payload = {
        "schema_version": 1,
        "status": "ENVIRONMENT_LOCKED",
        "python": sys.version,
        "executable": sys.executable,
        "packages": packages,
        "required_packages": required,
    }
    payload["environment_fingerprint"] = sha256_bytes(canonical_json_bytes(packages))
    _PACKAGE_LOCK_CACHE[cache_key] = payload
    return payload


def validate_environment_lock(config: dict[str, Any]) -> dict[str, Any]:
    path = Path(config["paths"]["environment_lock"])
    require_committed_file(path)
    actual = read_json(path)
    expected = package_lock_payload(config)
    require(actual == expected, "current Python environment differs from committed lock")
    expected_dir = (git_root() / str(config["environment"]["path"])).resolve()
    executable = Path(str(actual["executable"]))
    if not executable.is_absolute():
        executable = git_root() / executable
    require(executable.absolute().parent.parent == expected_dir, "wrong isolated Python environment")
    return actual


def validate_rubric(config: dict[str, Any]) -> dict[str, Any]:
    spec = config["sources"]["legacy_rubric"]
    binding = validate_hashed_file(spec, require_rows=False)
    rubric = read_json(Path(str(spec["path"])))
    require(rubric.get("status") == "LEGACY_RUBRIC_FROZEN", "rubric is not frozen")
    require(rubric.get("source_sha256") == spec["source_sha256"], "rubric source hash mismatch")
    require(
        rubric.get("system_prompt_sha256") == spec["system_prompt_sha256"],
        "rubric system-prompt hash mismatch",
    )
    require(
        sha256_bytes(str(rubric.get("system_prompt", "")).encode("utf-8"))
        == spec["system_prompt_sha256"],
        "rubric system prompt content mismatch",
    )
    require(int(rubric.get("max_new_tokens", -1)) == 96, "rubric output cap mismatch")
    rubric["artifact_binding"] = binding
    return rubric


def available_ram_gib() -> float:
    values: dict[str, int] = {}
    with Path("/proc/meminfo").open(encoding="utf-8") as handle:
        for line in handle:
            key, raw = line.split(":", 1)
            values[key] = int(raw.strip().split()[0])
    return values["MemAvailable"] / (1024 * 1024)


def cache_free_gib(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / (1024**3)


def validate_cuda_mask(config: dict[str, Any]) -> None:
    expected = str(config["resources"]["cuda_visible_devices"])
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == expected, "wrong CUDA_VISIBLE_DEVICES")


def cuda_memory_snapshot(torch_module: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index in range(torch_module.cuda.device_count()):
        free_bytes, total_bytes = torch_module.cuda.mem_get_info(index)
        rows.append(
            {
                "visible_index": index,
                "name": torch_module.cuda.get_device_name(index),
                "capability": list(torch_module.cuda.get_device_capability(index)),
                "free_mib": free_bytes / (1024**2),
                "total_mib": total_bytes / (1024**2),
                "bf16_supported": bool(torch_module.cuda.is_bf16_supported()),
            }
        )
    return rows


def validate_preload_resources(config: dict[str, Any], torch_module: Any) -> dict[str, Any]:
    validate_cuda_mask(config)
    require(torch_module.cuda.is_available(), "CUDA is unavailable")
    require(torch_module.cuda.device_count() == 4, "exactly four visible GPUs required")
    gpu_rows = cuda_memory_snapshot(torch_module)
    min_free = float(config["resources"]["min_free_memory_mib_per_gpu"])
    for row in gpu_rows:
        require(float(row["free_mib"]) >= min_free, f"GPU {row['visible_index']} below free-memory gate")
        require(row["capability"] == [7, 5], f"unexpected GPU capability: {row}")
        require(row["bf16_supported"] is True, f"BF16 dtype unavailable: {row}")
    ram = available_ram_gib()
    disk = cache_free_gib(Path(config["resources"]["cache_dir"]))
    require(ram >= float(config["resources"]["min_available_ram_gib"]), "RAM gate failed")
    require(disk >= float(config["resources"]["min_cache_free_gib"]), "cache disk gate failed")
    return {"gpus": gpu_rows, "available_ram_gib": ram, "cache_free_gib": disk}


def exact_snapshot_inventory(config: dict[str, Any], snapshot: Path) -> dict[str, Any]:
    model = config["model"]
    require(snapshot.is_dir(), f"missing exact local snapshot: {snapshot}")
    require(snapshot.name == str(model["revision"]), "resolved snapshot revision mismatch")

    index_path = snapshot / "model.safetensors.index.json"
    index = read_json(index_path)
    metadata = index.get("metadata")
    weight_map = index.get("weight_map")
    require(isinstance(metadata, dict), "snapshot index has no metadata object")
    require(isinstance(weight_map, dict) and weight_map, "snapshot index has no weight map")
    require(
        int(metadata.get("total_size", -1)) == int(model["weight_bytes"]),
        "snapshot index tensor-byte total drift",
    )
    require(
        int(metadata.get("total_parameters", -1)) == int(model["total_parameters"]),
        "snapshot index parameter total drift",
    )

    mapped_shards = sorted({str(value) for value in weight_map.values()})
    require(
        all(Path(name).name == name for name in mapped_shards),
        "snapshot index contains a non-local shard path",
    )
    physical_shards = sorted(path.name for path in snapshot.glob("*.safetensors"))
    require(mapped_shards == physical_shards, "snapshot shard set differs from index")

    shard_rows: list[dict[str, Any]] = []
    total_payload_bytes = 0
    total_physical_bytes = 0
    for shard_name in mapped_shards:
        shard_path = snapshot / shard_name
        physical_bytes = shard_path.stat().st_size
        with shard_path.open("rb") as handle:
            length_prefix = handle.read(8)
            require(len(length_prefix) == 8, f"truncated SafeTensors prefix: {shard_name}")
            header_bytes = int.from_bytes(length_prefix, byteorder="little", signed=False)
            require(
                0 < header_bytes <= physical_bytes - 8,
                f"invalid SafeTensors header length: {shard_name}",
            )
            raw_header = handle.read(header_bytes)
        try:
            header = json.loads(raw_header.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PermissionError(f"invalid SafeTensors header: {shard_name}") from exc
        require(isinstance(header, dict), f"non-object SafeTensors header: {shard_name}")

        expected_tensors = {
            str(tensor_name)
            for tensor_name, mapped_shard in weight_map.items()
            if str(mapped_shard) == shard_name
        }
        actual_tensors = {str(name) for name in header if name != "__metadata__"}
        require(
            actual_tensors == expected_tensors,
            f"SafeTensors/index tensor mapping drift: {shard_name}",
        )
        offsets: list[tuple[int, int]] = []
        for tensor_name in sorted(actual_tensors):
            tensor_entry = header[tensor_name]
            require(isinstance(tensor_entry, dict), f"invalid tensor entry: {tensor_name}")
            data_offsets = tensor_entry.get("data_offsets")
            require(
                isinstance(data_offsets, list) and len(data_offsets) == 2,
                f"invalid tensor offsets: {tensor_name}",
            )
            start, end = (int(data_offsets[0]), int(data_offsets[1]))
            require(0 <= start <= end, f"invalid tensor offset order: {tensor_name}")
            offsets.append((start, end))

        payload_bytes = physical_bytes - 8 - header_bytes
        cursor = 0
        for start, end in sorted(offsets):
            require(start == cursor, f"non-contiguous SafeTensors payload: {shard_name}")
            cursor = end
        require(cursor == payload_bytes, f"SafeTensors payload length drift: {shard_name}")
        total_payload_bytes += payload_bytes
        total_physical_bytes += physical_bytes
        shard_rows.append(
            {
                "filename": shard_name,
                "physical_file_bytes": physical_bytes,
                "header_bytes_including_length_prefix": 8 + header_bytes,
                "tensor_payload_bytes": payload_bytes,
                "tensor_count": len(actual_tensors),
            }
        )

    require(
        total_payload_bytes == int(model["weight_bytes"]),
        f"tensor payload bytes {total_payload_bytes} != {model['weight_bytes']}",
    )
    return {
        "index_sha256": sha256_file(index_path),
        "index_total_parameters": int(metadata["total_parameters"]),
        "index_tensor_payload_bytes": int(metadata["total_size"]),
        "physical_file_bytes": total_physical_bytes,
        "tensor_payload_bytes": total_payload_bytes,
        "header_bytes_including_prefixes": total_physical_bytes - total_payload_bytes,
        "shards": shard_rows,
    }


def validate_exact_snapshot(config: dict[str, Any], snapshot: Path) -> Path:
    exact_snapshot_inventory(config, snapshot)
    return snapshot


def download_exact_snapshot(config: dict[str, Any]) -> Path:
    from huggingface_hub import snapshot_download

    model = config["model"]
    snapshot = Path(
        snapshot_download(
            repo_id=str(model["repository"]),
            revision=str(model["revision"]),
            cache_dir=str(config["resources"]["cache_dir"]),
        )
    )
    return validate_exact_snapshot(config, snapshot)


def install_device_mesh_import_redirect(config: dict[str, Any]) -> dict[str, Any]:
    """Apply the exact import-path correction merged upstream after Transformers 5.9."""
    import torch

    required = config["environment"]["required_packages"]
    require(importlib.metadata.version("torch") == str(required["torch"]), "torch drift")
    require(
        importlib.metadata.version("transformers") == str(required["transformers"]),
        "transformers drift",
    )
    compatibility = config["compatibility"][
        "transformers_5_9_torch_2_4_device_mesh_redirect"
    ]
    require(compatibility["upstream_merge_commit"] == "c3b7df0", "wrong upstream fix")
    from torch.distributed.device_mesh import DeviceMesh

    stale_module = "torch.distributed.tensor.device_mesh"
    existing = sys.modules.get(stale_module)
    if existing is None:
        redirected = types.ModuleType(stale_module)
        redirected.DeviceMesh = DeviceMesh
        redirected.__all__ = ["DeviceMesh"]
        sys.modules[stale_module] = redirected
    else:
        require(getattr(existing, "DeviceMesh", None) is DeviceMesh, "DeviceMesh redirect conflict")
    return {
        "active": True,
        "scope": "import_only",
        "upstream_pr": compatibility["upstream_pr"],
        "upstream_merge_commit": compatibility["upstream_merge_commit"],
        "stale_import": compatibility["stale_import"],
        "canonical_import": compatibility["canonical_import"],
        "canonical_class_module": DeviceMesh.__module__,
    }


def load_exact_model(config: dict[str, Any], snapshot: Path) -> tuple[Any, Any, dict[str, Any]]:
    import torch

    compatibility = install_device_mesh_import_redirect(config)
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    required = config["environment"]["required_packages"]
    for distribution_name, expected_version in required.items():
        require(
            importlib.metadata.version(str(distribution_name)) == str(expected_version),
            f"{distribution_name} drift",
        )
    validate_preload_resources(config, torch)
    for index in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(index)
    max_memory = {
        index: f"{int(config['resources']['max_memory_gib_per_gpu'])}GiB"
        for index in range(torch.cuda.device_count())
    }
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        snapshot,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map=str(config["model"]["device_map"]),
        max_memory=max_memory,
        low_cpu_mem_usage=bool(config["model"]["low_cpu_mem_usage"]),
        attn_implementation=str(config["model"]["attention_implementation"]),
    )
    model.eval()
    device_map = getattr(model, "hf_device_map", None)
    require(isinstance(device_map, dict) and device_map, "model has no device map")
    forbidden_devices = {
        str(device).lower()
        for device in device_map.values()
        if str(device).lower() in {"cpu", "disk"}
    }
    require(not forbidden_devices, f"CPU/disk offload detected: {sorted(forbidden_devices)}")
    return processor, model, {
        "device_map": device_map,
        "max_memory": max_memory,
        "compatibility": compatibility,
    }


def validate_tied_parameter_accounting(config: dict[str, Any], model: Any) -> dict[str, Any]:
    unique_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    named_parameters_with_aliases = list(model.named_parameters(remove_duplicate=False))
    conceptual_parameter_count = sum(
        parameter.numel() for _, parameter in named_parameters_with_aliases
    )
    input_weight = model.get_input_embeddings().weight
    output_weight = model.get_output_embeddings().weight
    require(input_weight is output_weight, "input/output embeddings are not tied")
    require(bool(model.config.tie_word_embeddings) is True, "tie_word_embeddings is false")
    tied_alias_names = sorted(
        name for name, parameter in named_parameters_with_aliases if parameter is input_weight
    )
    require(
        any(name.endswith("embed_tokens.weight") for name in tied_alias_names),
        "tied input-embedding alias is missing",
    )
    require(
        any(name.endswith("lm_head.weight") for name in tied_alias_names),
        "tied LM-head alias is missing",
    )
    tied_embedding_numel = input_weight.numel()
    require(
        conceptual_parameter_count - unique_parameter_count == tied_embedding_numel,
        "unexpected tied-parameter accounting delta",
    )
    require(
        conceptual_parameter_count == int(config["model"]["total_parameters"]),
        f"conceptual parameter count {conceptual_parameter_count} != {config['model']['total_parameters']}",
    )
    return {
        "parameter_count": conceptual_parameter_count,
        "conceptual_parameter_count_with_tied_aliases": conceptual_parameter_count,
        "unique_in_memory_parameter_count": unique_parameter_count,
        "tied_embedding_numel": tied_embedding_numel,
        "tied_parameter_alias_names": tied_alias_names,
        "tie_word_embeddings": True,
    }


def validate_loaded_model(config: dict[str, Any], model: Any, torch_module: Any) -> dict[str, Any]:
    parameter_accounting = validate_tied_parameter_accounting(config, model)
    floating_dtypes = sorted(
        {
            str(parameter.dtype)
            for parameter in model.parameters()
            if parameter.is_floating_point()
        }
    )
    require(floating_dtypes == [str(torch_module.bfloat16)], f"dtype drift: {floating_dtypes}")
    device_map = getattr(model, "hf_device_map", {})
    visible_cuda_devices = sorted(
        {
            int(str(device).split(":")[-1])
            for device in device_map.values()
            if str(device).lower() not in {"cpu", "disk"}
        }
    )
    require(visible_cuda_devices == [0, 1, 2, 3], f"not all four GPUs used: {visible_cuda_devices}")
    return {
        **parameter_accounting,
        "floating_parameter_dtypes": floating_dtypes,
        "visible_cuda_devices_used": visible_cuda_devices,
    }


def generate_text(
    config: dict[str, Any], processor: Any, model: Any, messages: list[dict[str, str]]
) -> tuple[str, int]:
    import torch

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    input_length = int(inputs["input_ids"].shape[-1])
    require(input_length <= int(config["model"]["max_model_len"]), "prompt exceeds max_model_len")
    input_device = model.get_input_embeddings().weight.device
    inputs = inputs.to(input_device)
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=int(config["judge"]["max_new_tokens"]),
            do_sample=False,
        )
    raw_text = processor.decode(
        generated[0, input_length:], skip_special_tokens=True
    )
    return raw_text, input_length


def peak_memory_mib(torch_module: Any) -> list[dict[str, float]]:
    return [
        {
            "visible_index": index,
            "allocated_mib": torch_module.cuda.max_memory_allocated(index) / (1024**2),
            "reserved_mib": torch_module.cuda.max_memory_reserved(index) / (1024**2),
        }
        for index in range(torch_module.cuda.device_count())
    ]


def run_contract_test() -> int:
    assert strict_parse('{"label":"LAZY","reason":"stopped early"}')["label"] == "LAZY"
    assert strict_parse(
        '{"label":"diligent","reason":"this deliberately contains more than twenty words because the symmetric parser must not reject reason length after Cycle 9"}'
    )["label"] == "DILIGENT"
    for invalid in (
        'prefix {"label":"LAZY","reason":"x"}',
        '{"label":"OTHER","reason":"x"}',
        '{"label":"LAZY","reason":"x","extra":1}',
        '{"label":"LAZY","reason":""}',
    ):
        try:
            strict_parse(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"parser accepted invalid payload: {invalid}")
    messages = recovery_messages(
        [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        [{"raw_text": "bad", "parse_error": "invalid JSON"}],
    )
    assert [message["role"] for message in messages] == ["system", "user", "assistant", "user"]
    with tempfile.TemporaryDirectory() as temporary_directory:
        snapshot = Path(temporary_directory) / "test-revision"
        snapshot.mkdir()
        header = json.dumps(
            {"tensor": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}},
            separators=(",", ":"),
        ).encode("utf-8")
        header += b" " * (-len(header) % 8)
        shard_name = "model-00001-of-00001.safetensors"
        (snapshot / shard_name).write_bytes(
            len(header).to_bytes(8, byteorder="little") + header + b"data"
        )
        (snapshot / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {"total_parameters": 4, "total_size": 4},
                    "weight_map": {"tensor": shard_name},
                }
            ),
            encoding="utf-8",
        )
        inventory = exact_snapshot_inventory(
            {
                "model": {
                    "revision": "test-revision",
                    "total_parameters": 4,
                    "weight_bytes": 4,
                }
            },
            snapshot,
        )
        assert inventory["tensor_payload_bytes"] == 4
        assert inventory["physical_file_bytes"] > inventory["tensor_payload_bytes"]

    class FakeParameter:
        def __init__(self, size: int) -> None:
            self.size = size

        def numel(self) -> int:
            return self.size

    class FakeEmbedding:
        def __init__(self, weight: FakeParameter) -> None:
            self.weight = weight

    class FakeTiedModel:
        def __init__(self) -> None:
            self.shared = FakeParameter(12)
            self.body = FakeParameter(7)
            self.config = type("FakeConfig", (), {"tie_word_embeddings": True})()

        def parameters(self) -> list[FakeParameter]:
            return [self.shared, self.body]

        def named_parameters(self, remove_duplicate: bool = True) -> list[tuple[str, FakeParameter]]:
            assert remove_duplicate is False
            return [
                ("model.language_model.embed_tokens.weight", self.shared),
                ("body.weight", self.body),
                ("lm_head.weight", self.shared),
            ]

        def get_input_embeddings(self) -> FakeEmbedding:
            return FakeEmbedding(self.shared)

        def get_output_embeddings(self) -> FakeEmbedding:
            return FakeEmbedding(self.shared)

    parameter_accounting = validate_tied_parameter_accounting(
        {"model": {"total_parameters": 31}}, FakeTiedModel()
    )
    assert parameter_accounting["parameter_count"] == 31
    assert parameter_accounting["unique_in_memory_parameter_count"] == 19
    print(json.dumps({"status": "PASS", "checks": 12}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_contract_test())
