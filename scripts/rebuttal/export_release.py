#!/usr/bin/env python3
"""Export the rebuttal generations and judge labels (Cycles 40-42) as a git-trackable release snapshot.

  python scripts/rebuttal/export_release.py

Reads outputs/rebuttal_cycle40/{gen,judge,judge3}/ and writes outputs/rebuttal_cycle40/release/:
  gen/<job>.jsonl.gz                 one row per response, without the gold-answer fields
  judge/<judge>/<job>.jsonl.gz       legacy binary SER labels with raw judge outputs
  judge3/<judge>/<job>.jsonl.gz      three-way labels (NO_ATTEMPT / ATTEMPT_WRONG / ATTEMPT_CORRECT) with raw outputs
  MANIFEST.json                      row counts and sha256 of every file
Gold answers (`answer`, `aliases`) are removed; join on `qid` with MuSiQue (or GSM8K) to recover them. Model-written
text (responses, judge reasons) is kept unchanged and can itself contain answer strings. Partial worker files under
gen/side_archive/ are skipped because they are merged into the main files. gzip mtime is fixed, so reruns are
byte-identical.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "outputs/rebuttal_cycle40"
DST = SRC / "release"
GOLD_FIELDS = ("answer", "aliases")


def write_gz(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        for r in rows:
            gz.write((json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n").encode())
    data = buf.getvalue()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open() if l.strip()]


def main():
    manifest = {"source": "outputs/rebuttal_cycle40/{gen,judge,judge3}", "removed_fields": list(GOLD_FIELDS), "files": {}}
    for src in sorted((SRC / "gen").glob("*.jsonl")):
        rows = [{k: v for k, v in r.items() if k not in GOLD_FIELDS} for r in load(src)]
        rel = f"gen/{src.stem}.jsonl.gz"
        manifest["files"][rel] = {"rows": len(rows), "sha256": write_gz(DST / rel, rows)}
    for kind in ("judge", "judge3"):
        for src in sorted((SRC / kind).glob("*/*.jsonl")):
            rows = load(src)
            assert not any(f in r for r in rows for f in GOLD_FIELDS), src
            rel = f"{kind}/{src.parent.name}/{src.stem}.jsonl.gz"
            manifest["files"][rel] = {"rows": len(rows), "sha256": write_gz(DST / rel, rows)}
    (DST / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{len(manifest['files'])} files, {sum(f['rows'] for f in manifest['files'].values())} rows -> {DST}")


if __name__ == "__main__":
    main()
