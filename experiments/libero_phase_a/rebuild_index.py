"""Rebuild demo_index.json for newly extracted Wan features."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
wan_dir = Path(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data/wan_features_full"))
out = wan_dir / "demo_index.json"

index = {}
task_dirs = sorted([d for d in wan_dir.iterdir() if d.is_dir()])
for td in task_dirs:
    demos = sorted([f.name for f in td.glob("*.pt")])
    if demos:
        # Store as relative paths including task subdir
        index[td.name] = [f"{td.name}/{d}" for d in demos]

out.write_text(json.dumps(index, indent=2))
n_tasks = len(index)
n_demos = sum(len(v) for v in index.values())
print(f"Rebuilt {out}: {n_tasks} tasks, {n_demos} demos total")
for t, d in index.items():
    print(f"  {len(d):3d}  {t}")
