"""LA-HQNN diagnostics — mount layout and import path probe (CPU, seconds)."""
import sys
from pathlib import Path

root = Path("/kaggle/input")
print("input tree (depth<=3):")
for p in sorted(root.rglob("*")):
    depth = len(p.relative_to(root).parts)
    if depth <= 3:
        print("  " * depth, p.relative_to(root), "/" if p.is_dir() else "")

for name in ("ptbxl_database.csv", "scp_statements.csv"):
    hits = list(root.rglob(name))
    print(f"{name}: {hits[:3]}")

for d in root.rglob("*"):
    if d.is_dir() and d.name in ("records100", "records500", "WFDB"):
        print("waveform dir:", d, "entries:", len(list(d.glob("*"))))
