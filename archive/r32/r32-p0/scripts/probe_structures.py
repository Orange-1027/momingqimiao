"""Structure probe: file-name/signature distribution per experiment family.

Writes work/structure_probe.json with, per top-level family: file counts, top file names,
candidate run-container dirs (dirs containing signature files), sample relative paths.
No hashing. Read-only.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

SIGNATURES = [
    "completed.json", "frozen-config.json", "rounds.jsonl", "preregistered.json",
    "aggregate-audit.json", "run.json", "summary.json", "manifest.json", "training.json",
    "decision.json", "experiment.json", "result.json", "evaluation.json", "metrics.json",
    "events.jsonl", "history.jsonl", "state.json", "config.json", "records.jsonl",
]
SIG_SET = set(SIGNATURES)


def main() -> int:
    root = C.PRIMARY_EXP_ROOT
    fams = sorted([d for d in root.iterdir() if d.is_dir()])
    report = {}
    for fam in fams:
        name_counter = Counter()
        dir_status = defaultdict(set)  # dir -> set of signature names
        total_files = 0
        total_bytes = 0
        n_sqlite = 0
        sample_paths = []
        n_dirs = 0
        for dirpath, dirnames, filenames in os.walk(fam):
            dirnames[:] = [d for d in dirnames if d not in (".git", "__pycache__", "node_modules")]
            rel_dir = os.path.relpath(dirpath, fam)
            n_dirs += 1
            for fn in filenames:
                p = Path(dirpath) / fn
                try:
                    st = p.stat()
                except OSError:
                    continue
                total_files += 1
                total_bytes += st.st_size
                low = fn.lower()
                name_counter[low] += 1
                if low.endswith(".sqlite"):
                    n_sqlite += 1
                if low in SIG_SET:
                    dir_status[rel_dir].add(low)
                if len(sample_paths) < 25 and rel_dir != ".":
                    sample_paths.append(os.path.join(rel_dir, fn))
        containers = [
            {"rel_dir": d, "signatures": sorted(v)}
            for d, v in dir_status.items()
            if len(v) >= 1
        ]
        containers.sort(key=lambda x: x["rel_dir"])
        report[fam.name] = {
            "n_files": total_files,
            "n_dirs": n_dirs,
            "bytes": total_bytes,
            "n_sqlite": n_sqlite,
            "top_file_names": name_counter.most_common(30),
            "n_container_dirs": len(containers),
            "containers_sample": containers[:15],
            "sample_paths": sample_paths,
        }
    C.write_json(C.WORK_DIR / "structure_probe.json", {"generated_at": C.now_iso(), "families": report})
    # compact console summary
    rows = []
    for fam, info in sorted(report.items()):
        rows.append(f"{fam:38s} files={info['n_files']:6d} dirs={info['n_dirs']:5d} "
                    f"containers={info['n_container_dirs']:4d} sizeMB={info['bytes']/1e6:7.1f} "
                    f"sig={','.join(a for a, _ in info['top_file_names'][:6])}")
    print("\n".join(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
