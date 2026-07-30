#!/usr/bin/env python3
"""Execute one detached Cycle 6 job with durable log and runtime provenance."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a command is required after --")
    resume_command = shlex.join(command)
    manifest = {
        "schema_version": 1,
        "status": "RUNNING",
        "session": args.session,
        "gpu": args.gpu,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "command": command,
        "command_shell": resume_command,
        "resume_command": resume_command,
        "working_directory": str(Path.cwd()),
        "log": str(args.log),
        "runtime_manifest": str(args.runtime),
        "worker_pid": os.getpid(),
        "started_at_utc": now(),
    }
    write_json(args.runtime, manifest)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("a", encoding="utf-8") as handle:
        handle.write(f"[runtime] {json.dumps(manifest, ensure_ascii=False, sort_keys=True)}\n")
        handle.flush()
        process = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, text=True)
        handle.write(f"[runtime] exit_code={process.returncode} ended_at_utc={now()}\n")
        handle.flush()
        os.fsync(handle.fileno())
    final = {
        **manifest,
        "status": "COMPLETE" if process.returncode == 0 else "FAILED",
        "exit_code": process.returncode,
        "ended_at_utc": now(),
    }
    write_json(args.runtime, final)
    return process.returncode


if __name__ == "__main__":
    raise SystemExit(main())
