"""CPU-only verification recovery for Cycle 30's JSON integer-key mismatch.

The frozen subject code and sealed reports stay byte-identical. Compare each
recomputed report with the exact bytes that the original writer serialized,
while retaining every original record, identity, label and budget check.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import time

from lazymode import gsm8k_prefix_control as frozen
from lazymode.evidence_steering.contracts import canonical, immutable, read, require, sha, write

SOURCES = ["lazymode/gsm8k_prefix_verification.py", "scripts/verify_gsm8k_prefix_control.py",
           "tests/test_gsm8k_prefix_verification.py"]


def compare_persisted(path, obj):
    path = Path(path)
    require(path.is_file(), "Recovery cannot create missing stage artifacts")
    require(path.read_bytes() == (canonical(obj) + "\n").encode(),
            "Recomputed serialized stage bytes differ: " + str(path))


@contextmanager
def recovery_bindings(root, stage_audit):
    """Confine the comparison adapter to this CPU verifier process; restore it."""
    original_stage, original_immutable, original_write = frozen.process_stage, frozen.immutable, frozen.write

    def checked_stage(config, stage, verify=False):
        require(verify, "Recovery accepts verification only")
        frozen.sealed(root, stage)
        permitted = {root / "reports" / (stage + suffix) for suffix in (".json", ".completed.json")}
        compared = []

        def compare_only(path, obj):
            path = Path(path)
            require(path in permitted and path not in compared, "Unexpected stage artifact write")
            compare_persisted(path, obj)
            compared.append(path)

        frozen.immutable = compare_only
        try:
            # Run every original record/attempt/metric validation. The only two
            # writes in this route are intercepted by byte-exact comparisons.
            report = original_stage(config, stage, verify=False)
        finally:
            frozen.immutable = original_immutable
        require(set(compared) == permitted, "Missing report/seal reconstruction")
        stage_audit[stage] = {"serialized_report_and_seal_identical": True,
                              "compared_sha256": {str(p): sha(p) for p in compared}}
        return report

    def capture_verification(path, obj):
        require(Path(path) == root / "reports/verification.json", "Unexpected verifier write")
        require(obj.get("verified") is True, "Incomplete verification")

    frozen.process_stage, frozen.write = checked_stage, capture_verification
    try:
        yield
    finally:
        frozen.process_stage, frozen.immutable, frozen.write = original_stage, original_immutable, original_write


def recover(config=frozen.CONFIG):
    started = time.monotonic()
    c, root, _, _, _ = frozen.authenticate(config)
    require(read(root / "status.json")["status"] == "BLOCKED"
            and read(root / "status.json")["error"] == "Report replay differs", "Different recovery scope")
    require(not (root / "runtime/completion.json").exists(), "Completion already exists")
    recovery = root / "recovery"
    require(not recovery.exists(), "Recovery already attempted; inspect existing audit")
    failure = read(root / "status.json")
    immutable(recovery / "controller_failure.json", failure)
    immutable(recovery / "preflight_verification.json", read(root / "reports/verification.json"))
    dependencies = [root / "data/manifest.json", root / "runtime/started.json",
                    *[root / "reports" / (s + ".completed.json") for s in frozen.STAGES]]
    manifest = {"kind": "serialization-comparison-only", "config_sha256": sha(config),
                "source_sha256": {p: sha(p) for p in SOURCES},
                "dependencies": {str(p): sha(p) for p in dependencies}, "model_calls": 0}
    immutable(recovery / "manifest.json", manifest)
    stage_audit = {}
    with recovery_bindings(root, stage_audit):
        verification = frozen.verify(config)
    require(set(stage_audit) == set(frozen.STAGES), "Missing completed stage")
    require(verification["totals"]["physical_requests"] == 3199, "Physical request count differs")
    # Recheck immutable dependencies and both old/new code after the full audit.
    frozen.authenticate(config)
    for name, expected in {**manifest["source_sha256"], **manifest["dependencies"]}.items():
        require(sha(name) == expected, "Recovery dependency changed: " + name)
    outcome = read(root / "reports/fork.json")
    audit = {"verified": True, "reason": "integer histogram keys become strings in JSON",
             "comparison": "byte-exact canonical original serialization, including newline",
             "stages": stage_audit, "verification": verification, "model_calls": 0,
             "seconds": time.monotonic() - started, "manifest_sha256": sha(recovery / "manifest.json")}
    immutable(recovery / "verification.json", audit)
    paths = [recovery / name for name in ("controller_failure.json", "preflight_verification.json",
                                         "manifest.json", "verification.json")]
    immutable(recovery / "completed.json", {"artifacts": {str(p): sha(p) for p in paths}})
    # These are the mutable operational status/output slots the original
    # controller would have written after successful verification.
    write(root / "reports/verification.json", verification)
    status = {"status": "COMPLETE" if outcome["measurement_passed"] else "MEASUREMENT_NO_GO",
              "stage": "fork", "verified": True,
              "local_correctness_control": outcome["local_correctness_control"],
              "seconds": failure["seconds"], "original_controller_status": "BLOCKED",
              "verification_recovery": str(recovery / "completed.json")}
    immutable(root / "runtime/completion.json", {"status": status, "verification": verification,
              "recovery_seal_sha256": sha(recovery / "completed.json")})
    write(root / "status.json", status)
    return status


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=frozen.CONFIG)
    print(canonical(recover(p.parse_args().config)))
