#!/usr/bin/env python3
"""Static guard for the inert Cycle 11 successor scaffold."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

try:
    from scripts.cycle11_availability_contract import load_config, validate_preparation_contract
except ModuleNotFoundError:  # direct ``python scripts/...`` execution
    from cycle11_availability_contract import load_config, validate_preparation_contract


TOP_LEVEL_HEAVY_IMPORTS = {"torch", "transformer_lens", "transformers", "datasets", "lazymode.model"}
AUTHORIZATION_HEADING = "Cycle 11 preparation-only authorization (2026-08-30)"


def top_level_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    return imports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--rsd", type=Path, default=Path("RSD.md"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    validate_preparation_contract(config)
    rsd_text = args.rsd.read_text(encoding="utf-8")
    if "## Status: EXECUTING" not in rsd_text or "## Cycle: 10" not in rsd_text:
        raise RuntimeError("Cycle 10 must remain the active EXECUTING cycle")
    if AUTHORIZATION_HEADING not in rsd_text:
        raise RuntimeError("RSD lacks the explicit Cycle 11 preparation-only authorization")

    files = {name: Path(path) for name, path in config["preparation"]["files"].items()}
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing preparation files: {missing}")
    heavy: dict[str, list[str]] = {}
    for name in ("prefix_sanity", "extractor", "analyzer", "guard"):
        imported = top_level_imports(files[name]) & TOP_LEVEL_HEAVY_IMPORTS
        if imported:
            heavy[name] = sorted(imported)
    if heavy:
        raise RuntimeError(f"Preparation entry points have prohibited top-level heavy imports: {heavy}")

    dependency = config["dependency"]
    non_null_dependencies = {
        f"{section}.{key}": value
        for section, values in dependency.items()
        for key, value in values.items()
        if (key.endswith("_path") or key.endswith("_sha256")) and value is not None
    }
    if non_null_dependencies:
        raise RuntimeError(f"Real artifact dependencies were resolved prematurely: {non_null_dependencies}")
    print(json.dumps({
        "status": "CYCLE11_PREPARATION_GUARD_PASS",
        "scientific_execution_authorized": False,
        "files": {name: str(path) for name, path in files.items()},
    }, sort_keys=True))


if __name__ == "__main__":
    main()
