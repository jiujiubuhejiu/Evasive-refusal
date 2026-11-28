#!/usr/bin/env python3
"""Merge parallel-helper side files (gen/<job>__x.jsonl, resid/<job>__x/) into the main job files.

Run only after every worker writing to <job> has stopped. Rows are deduplicated by key (main file wins);
side files are archived under gen/side_archive/ and resid/side_archive/.
  python scripts/rebuttal/merge_side.py e3
"""
import json
import shutil
import sys
from pathlib import Path

import torch

O = Path(__file__).resolve().parents[2] / "outputs/rebuttal_cycle40"
job = sys.argv[1]
main = O / f"gen/{job}.jsonl"
main.touch(exist_ok=True)
keys = {json.loads(l)["key"] for l in main.open() if l.strip()}
added = 0
(O / "gen/side_archive").mkdir(exist_ok=True)
with main.open("a") as fp:
    for side in sorted(O.glob(f"gen/{job}__*.jsonl")):
        for line in side.open():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["key"] in keys:
                continue
            fp.write(json.dumps(r) + "\n")
            keys.add(r["key"])
            added += 1
        shutil.move(str(side), O / "gen/side_archive" / side.name)
rdir = O / f"resid/{job}"
rdir.mkdir(parents=True, exist_ok=True)
have = set()
for f in rdir.glob("part_*.pt"):
    have |= set(torch.load(f, map_location="cpu", weights_only=False)["keys"])
n = 1 + max([int(f.stem.split("_")[1]) for f in rdir.glob("part_*.pt")] or [-1])
(O / "resid/side_archive").mkdir(exist_ok=True)
moved = 0
for sd in sorted(O.glob(f"resid/{job}__*")):
    for f in sorted(sd.glob("part_*.pt")):
        b = torch.load(f, map_location="cpu", weights_only=False)
        keep = [i for i, k in enumerate(b["keys"]) if k not in have]
        if keep:
            torch.save({"keys": [b["keys"][i] for i in keep], "resid": b["resid"][keep]}, rdir / f"part_{n:05d}.pt")
            have |= {b["keys"][i] for i in keep}
            n += 1
            moved += len(keep)
    shutil.move(str(sd), O / "resid/side_archive" / sd.name)
print(json.dumps({"job": job, "rows_added": added, "total_rows": len(keys), "resid_rows_moved": moved}))
